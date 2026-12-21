"""在 BFCL Non-Live 子集上评测 ToolRL 模型（自实现的轻量评测，非官方排行榜流程）。

类别：
- simple_python / multiple / parallel / parallel_multiple：Non-Live AST，检查调用是否正确
- irrelevance：给出的工具都不适用，模型不应调用任何工具

prompt 沿用 ToolRL 官方 BFCL handler（benchmarks/BFCL/rlla_qwen.py）的模板：
工具列表写成 "Name / Description / Parameters"，user 消息末尾附上
"没有合适工具或缺参数时直接回复、不要调用工具" 的提示。
解析与官方 handler 的 decode_ast 一致：取最后一个 <tool_call> 块，逐行解析 JSON，
跳过解析失败和名为 "None" 的调用。打分用 bfcl_checker.py（移植自 BFCL 官方 AST checker）。

先下载数据（固定到 gorilla 仓库的一个 commit）：
uv run python experiments/toolrl/bfcl_eval.py --prepare

评测 base model：
uv run python experiments/toolrl/bfcl_eval.py --output experiments/toolrl/eval-results/bfcl-base.jsonl

评测训练后的权重：
uv run python experiments/toolrl/bfcl_eval.py \
    --model-path trio://<your_sampler_weights_path> \
    --output experiments/toolrl/eval-results/bfcl-step20.jsonl
"""

import argparse
import asyncio
import copy
import json
from pathlib import Path
from typing import Any

import httpx
import pytrio as trio
from tqdm import tqdm

from bfcl_checker import ast_checker, is_empty_output, is_function_calling_format_output
from protocol import build_prompt, completion_to_response, stop_sequences


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "datasets" / "bfcl"
BFCL_COMMIT = "f7cf7359b7"  # gorilla 仓库中 bfcl_eval/data 最近一次更新的 commit
BFCL_BASE_URL = (
    f"https://raw.githubusercontent.com/ShishirPatil/gorilla/{BFCL_COMMIT}/berkeley-function-call-leaderboard/bfcl_eval/data"
)
AST_CATEGORIES = ["simple_python", "multiple", "parallel", "parallel_multiple"]
ALL_CATEGORIES = [*AST_CATEGORIES, "irrelevance"]
PYTHON_HINT = " Note that the provided function is in Python 3 syntax."

JSON_STRING = """{"name": "Tool name", "parameters": {"Parameter name": "Parameter content", "... ...": "... ..."}}
{"name": "... ...", "parameters": {"... ...": "... ...", "... ...": "... ..."}}"""

# 与 ToolRL 官方 rlla_qwen.py 中的 SYS 一致
SYSTEM_TEMPLATE = """You are a helpful multi-turn dialogue assistant capable of leveraging tool calls to solve user tasks and provide structured chat responses.

**Available Tools**
In your response, you can use the following tools:
{tools}

**Steps for Each Turn**
1. **Think:** Recall relevant context and analyze the current user goal.
2. **Decide on Tool Usage:** If a tool is needed, specify the tool and its parameters.
3. **Respond Appropriately:** If a response is needed, generate one while maintaining consistency across user queries.

**Output Format**
```plaintext
<think> Your thoughts and reasoning </think>
<tool_call>
{json_string}
...
</tool_call>
<response> AI's final response </response>
```

**Important Notes**
1. You must always include the `<think>` field to outline your reasoning. Provide at least one of `<tool_call>` or `<response>`. Decide whether to use `<tool_call>` (possibly multiple times), `<response>`, or both.
2. You can invoke multiple tool calls simultaneously in the `<tool_call>` fields. Each tool call should be a JSON object with a "name" field and an "parameters" field containing a dictionary of parameters. If no parameters are needed, leave the "parameters" field an empty dictionary.
3. Refer to the previous dialogue records in the history, including the user's queries, previous `<tool_call>`, `<response>`, and any tool feedback noted as `<obs>` (if exists).
"""

USER_SUFFIX = (
    "\nIf there's no appropriate tools to apply or required parameters are missing, please directly inform me "
    "in your response without any tool call, or call the tool with the name as 'None'. Otherwise, you should use "
    "one or more necessary tool calls to complete the given task in this turn."
)


def parse_args() -> argparse.Namespace:
    """解析评测参数。"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prepare", action="store_true", help="下载 BFCL 数据后退出")
    parser.add_argument("--categories", nargs="+", default=ALL_CATEGORIES, choices=ALL_CATEGORIES)
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--model-path", default=None, help="save_weights_for_sampler 返回的 trio:// 路径；留空评测 base model")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=0, help="每个类别只评测前 N 题；0 表示全部")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--think-prefill",
        action="store_true",
        help="在 prompt 末尾预填 <think>（开启 thinking 渲染），模型直接续写思考内容；默认不预填，与官方一致",
    )
    parser.add_argument("--output", type=Path, default=SCRIPT_DIR / "eval-results" / "bfcl-base.jsonl")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------


def data_files(category: str) -> list[tuple[str, Path]]:
    """返回某类别需要的 (远程相对路径, 本地路径)。"""
    files = [(f"BFCL_v4_{category}.json", DATA_DIR / f"BFCL_v4_{category}.json")]
    if category != "irrelevance":
        files.append(
            (f"possible_answer/BFCL_v4_{category}.json", DATA_DIR / "possible_answer" / f"BFCL_v4_{category}.json")
        )
    return files


def prepare_data(categories: list[str]) -> None:
    """下载题目和标准答案；本地已存在则跳过。"""
    for category in categories:
        for remote, local in data_files(category):
            if local.exists():
                print(f"已存在，跳过: {local}")
                continue
            local.parent.mkdir(parents=True, exist_ok=True)
            response = httpx.get(f"{BFCL_BASE_URL}/{remote}", follow_redirects=True, timeout=60.0)
            response.raise_for_status()
            local.write_bytes(response.content)
            print(f"已下载: {local} ({len(response.content) / 1024:.0f} KB)")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """BFCL 的 .json 文件实际是每行一个 JSON。"""
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_category(category: str, limit: int) -> list[dict[str, Any]]:
    """读取一个类别的题目，并把标准答案按 id 合并进去。"""
    entries = read_jsonl(DATA_DIR / f"BFCL_v4_{category}.json")
    if category != "irrelevance":
        answers = {row["id"]: row["ground_truth"] for row in read_jsonl(DATA_DIR / "possible_answer" / f"BFCL_v4_{category}.json")}
        for entry in entries:
            entry["ground_truth"] = answers[entry["id"]]
    if limit > 0:
        entries = entries[:limit]
    for entry in entries:
        entry["category"] = category
    return entries


# ---------------------------------------------------------------------------
# prompt 与解析
# ---------------------------------------------------------------------------


def format_tools(functions: list[dict[str, Any]]) -> str:
    """把 BFCL 函数文档转成 ToolRL 训练数据里的工具列表格式（加 Python 语法提示）。"""
    lines = []
    for index, function in enumerate(functions, start=1):
        lines.append(
            f"{index}. Name: {function['name']}\n"
            f"Description: {function['description']}{PYTHON_HINT}\n"
            f"Parameters: {json.dumps(function['parameters'].get('properties', {}))}"
        )
    return "\n".join(lines)


def build_messages(entry: dict[str, Any]) -> tuple[str, str]:
    """返回 (system, user) 两段文本；Non-Live 类别只有单轮单条 user 消息。"""
    system = SYSTEM_TEMPLATE.format(tools=format_tools(entry["function"]), json_string=JSON_STRING)
    user_turns = [message for message in entry["question"][0] if message["role"] == "user"]
    user = "**Dialogue Records History**\n" + "\n".join(
        f"<user> {message['content'].strip()}{USER_SUFFIX} </user>" for message in user_turns
    )
    return system, user


def decode_ast(text: str) -> list[dict[str, Any]]:
    """与官方 handler 一致：取最后一个 <tool_call> 块，逐行解析，跳过失败行和名为 None 的调用。"""
    if "<tool_call>" not in text:
        return []
    block = text.split("<tool_call>")[-1].split("</tool_call>")[0].strip()
    decoded = []
    for line in block.split("\n"):
        try:
            call = json.loads(line)
            name = call["name"]
            if name.strip().lower() == "none":
                continue
            decoded.append({name: call["parameters"]})
        except Exception:
            continue
    return decoded


def score_entry(entry: dict[str, Any], decoded: list[dict[str, Any]]) -> dict[str, Any]:
    """irrelevance 要求不调用；其余类别先检查输出格式，再走 AST 检查。"""
    if entry["category"] == "irrelevance":
        valid = is_empty_output(decoded)
        return {"valid": valid, "error_type": "" if valid else "irrelevance:called_function"}
    if not is_function_calling_format_output(decoded):
        return {"valid": False, "error_type": "ast_decoder:wrong_output_format"}
    try:
        result = ast_checker(
            [copy.deepcopy(function) for function in entry["function"]],
            decoded,
            entry["ground_truth"],
            entry["category"],
        )
    except Exception as error:  # 模型输出了非常规类型等，按错误处理
        return {"valid": False, "error_type": f"checker_exception:{type(error).__name__}"}
    return {"valid": bool(result["valid"]), "error_type": result.get("error_type", "")}


# ---------------------------------------------------------------------------
# 评测主流程
# ---------------------------------------------------------------------------


async def evaluate_entry(
    entry: dict[str, Any],
    sampling_client: Any,
    tokenizer: Any,
    args: argparse.Namespace,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    """采样一条回复、解析并打分。"""
    system, user = build_messages(entry)
    prompt = build_prompt(tokenizer, system, user, args.think_prefill)
    params = trio.SamplingParams(
        max_tokens=args.max_tokens,
        seed=args.seed,
        temperature=args.temperature,
        stop=stop_sequences(tokenizer),
    )
    async with semaphore:
        response = await sampling_client.sample_async(
            prompt=trio.ModelInput.from_ints(prompt),
            num_samples=1,
            sampling_params=params,
            return_text=True,
        )
    sequence = response.sequences[0]
    text = sequence.text if sequence.text is not None else tokenizer.decode(sequence.tokens, skip_special_tokens=False)
    text = completion_to_response(text, tokenizer, args.think_prefill)
    decoded = decode_ast(text)
    return {
        "id": entry["id"],
        "category": entry["category"],
        "text": text,
        "decoded": decoded,
        "num_tokens": len(sequence.tokens),
        **score_entry(entry, decoded),
    }


def summarize(results: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    """按类别统计准确率；AST 总分为四个 AST 类别的简单平均（与 BFCL 的 Non-Live AST 汇总方式一致）。"""
    by_category: dict[str, dict[str, Any]] = {}
    for category in args.categories:
        rows = [row for row in results if row["category"] == category]
        if rows:
            by_category[category] = {"accuracy": sum(row["valid"] for row in rows) / len(rows), "count": len(rows)}
    ast_scores = [by_category[c]["accuracy"] for c in AST_CATEGORIES if c in by_category]
    return {
        "base_model": args.base_model,
        "model_path": args.model_path,
        "temperature": args.temperature,
        "think_prefill": args.think_prefill,
        "bfcl_commit": BFCL_COMMIT,
        "categories": by_category,
        "non_live_ast_average": sum(ast_scores) / len(ast_scores) if ast_scores else None,
        "avg_gen_tokens": sum(row["num_tokens"] for row in results) / len(results),
    }


async def evaluate(args: argparse.Namespace) -> None:
    """创建采样客户端，并发评测全部题目并落盘。"""
    entries = [entry for category in args.categories for entry in load_category(category, args.limit)]
    service_client = trio.ServiceClient(
        display_name="agentic-rl-lab-toolrl-bfcl-eval",
        description="ToolRL BFCL 评测会话：在 BFCL Non-Live 子集上评测工具调用能力。",
    )
    sampling_client = await service_client.create_sampling_client_async(
        base_model=args.base_model,
        model_path=args.model_path,
    )
    tokenizer = sampling_client.get_tokenizer()
    semaphore = asyncio.Semaphore(args.concurrency)

    results: list[dict[str, Any]] = [{}] * len(entries)
    with tqdm(total=len(entries), desc="BFCL eval", unit="example") as progress:

        async def run(index: int, entry: dict[str, Any]) -> None:
            results[index] = await evaluate_entry(entry, sampling_client, tokenizer, args, semaphore)
            progress.update(1)

        await asyncio.gather(*(run(index, entry) for index, entry in enumerate(entries)))

    summary = summarize(results, args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for row in results:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"逐条结果: {args.output}\n汇总: {summary_path}")


def main() -> None:
    args = parse_args()
    if args.prepare:
        prepare_data(args.categories)
        return
    missing = [str(local) for category in args.categories for _, local in data_files(category) if not local.exists()]
    if missing:
        raise FileNotFoundError("缺少 BFCL 数据，请先运行 --prepare:\n" + "\n".join(missing))
    asyncio.run(evaluate(args))


if __name__ == "__main__":
    main()
