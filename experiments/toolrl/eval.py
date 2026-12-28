"""在 ToolRL 留出的 test 集上评测 base model 或训练后的 sampler weights。

指标（全部基于 reward.py，与训练奖励同一套规则）：
- reward_mean / format_mean / correct_mean：总奖励与分项均值
- format_pass_rate：格式完全正确的比例
- exact_match：预测工具调用列表与标准答案完全一致的比例（只统计含工具调用的样本）
- response_format_pass_rate：标准答案只含 <response> 的样本里，格式正确的比例

评测 base model:
uv run python experiments/toolrl/eval.py --output experiments/toolrl/eval-results/base.jsonl

评测训练后的权重:
uv run python experiments/toolrl/eval.py \
    --model-path trio://<your_sampler_weights_path> \
    --output experiments/toolrl/eval-results/step20.jsonl

默认 temperature=0（贪心解码），每题 1 条；需要估计方差时可改为 --temperature 1.0 --n 4。

汇总同时给出 all（全量）和 clean（去掉 test_exclude.json 中标准答案有误的样本）两组指标。
更新排除列表后，不必重新采样，用 --summarize-only 重新汇总已有结果即可。
重算时会核对本次采样的题目集合（含 --limit 的影响），请保留同一次评测的全部行。
"""

import argparse
import asyncio
import hashlib
import json
import warnings
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytrio as trio
from tqdm import tqdm

from data import ToolExample, load_examples
from protocol import build_prompt, completion_to_response, stop_sequences
from reward import RewardConfig, score_response


SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_FIELDS = ("base_model", "model_path", "n", "temperature", "strict_think_newline", "think_prefill")


def parse_args() -> argparse.Namespace:
    """解析评测参数。"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=SCRIPT_DIR / "datasets" / "test.jsonl")
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--model-path", default=None, help="save_weights_for_sampler 返回的 trio:// 路径；留空评测 base model")
    parser.add_argument("--n", type=int, default=1, help="每题采样条数")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=0, help="只评测前 N 题；0 表示全部")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--strict-think-newline",
        action="store_true",
        help="不把 </think> 后的双换行归一成单换行（与官方格式检查完全一致）",
    )
    parser.add_argument(
        "--think-prefill",
        action="store_true",
        help="在 prompt 末尾预填 <think>（开启 thinking 渲染），模型直接续写思考内容；默认不预填，与官方一致",
    )
    parser.add_argument("--output", type=Path, default=SCRIPT_DIR / "eval-results" / "base.jsonl")
    parser.add_argument(
        "--exclude-file",
        type=Path,
        default=SCRIPT_DIR / "test_exclude.json",
        help="标准答案有误的样本 id 列表；汇总时额外报告去掉它们的干净子集",
    )
    parser.add_argument("--summarize-only", action="store_true", help="不采样，只根据 --output 已有的逐条结果重新汇总")
    return parser.parse_args()


async def evaluate_example(
    index: int,
    example: ToolExample,
    sampling_client: Any,
    tokenizer: Any,
    args: argparse.Namespace,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    """对一道题采样 n 条并逐条打分。"""
    prompt = build_prompt(tokenizer, example.instruction, example.input, args.think_prefill)
    params = trio.SamplingParams(
        max_tokens=args.max_tokens,
        seed=args.seed + index,
        temperature=args.temperature,
        top_p=args.top_p,
        stop=stop_sequences(tokenizer),
    )
    async with semaphore:
        response = await sampling_client.sample_async(
            prompt=trio.ModelInput.from_ints(prompt),
            num_samples=args.n,
            sampling_params=params,
            return_text=True,
        )
    if len(response.sequences) != args.n:
        raise ValueError(f"ToolRL 样本 {example.id} 请求 {args.n} 条回答，实际返回 {len(response.sequences)} 条")
    generations = []
    for sequence in response.sequences:
        text = sequence.text
        if text is None:
            text = tokenizer.decode(sequence.tokens, skip_special_tokens=False)
        text = completion_to_response(text, tokenizer, args.think_prefill)
        result = score_response(
            text,
            example.ground_truth,
            RewardConfig(normalize_think_newline=not args.strict_think_newline),
        )
        generations.append(
            {
                "text": text,
                "stop_reason": str(getattr(sequence, "stop_reason", "")),
                "num_tokens": len(sequence.tokens),
                "reward": result.reward,
                "format_reward": result.format_reward,
                "correct_reward": result.correct_reward,
                "exact_match": result.exact_match,
            }
        )
    return {
        "id": example.id,
        "eval_config": {key: getattr(args, key) for key in EVAL_FIELDS},
        "has_tool_call": example.has_tool_call,
        "prompt_tokens": len(prompt),
        "ground_truth": example.ground_truth,
        "generations": generations,
    }


def load_excluded_ids(path: Path | None) -> set[str]:
    """读取标准答案有误的样本 id；文件不存在时返回空集合。"""
    if path is None or not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(item["id"]) for item in data["excluded"]}


def ids_digest(ids: list[str]) -> str:
    """Hash the selected IDs independently of JSONL line order."""
    if not ids:
        raise ValueError("ToolRL 评测结果为空")
    if any(not isinstance(key, str) or not key.strip() for key in ids):
        raise ValueError("ToolRL 题目 ID 缺失或无效")
    if len(set(ids)) != len(ids):
        raise ValueError("ToolRL 题目 ID 重复，请检查数据或逐条结果")
    return hashlib.sha256(json.dumps(sorted(ids)).encode("utf-8")).hexdigest()


def validate_batch(results: list[dict[str, Any]], summary_path: Path) -> None:
    """Check the complete batch before applying exclusions or replacing a summary."""
    if any(not isinstance(row, dict) for row in results):
        raise ValueError("ToolRL 逐条结果格式无效")
    digest = ids_digest([row.get("id") for row in results])
    if all("eval_batch" not in row for row in results):
        # Legacy rows have no manifest. A previous summary can still detect lost lines.
        if summary_path.exists():
            previous = json.loads(summary_path.read_text(encoding="utf-8"))
            if not isinstance(previous, dict) or not isinstance(previous.get("all"), dict):
                raise ValueError("ToolRL 已有汇总格式无效")
            if "eval_batch" in previous:
                raise ValueError("ToolRL 逐条结果缺少已有汇总记录的批次信息")
            if previous["all"].get("num_examples") != len(results):
                raise ValueError("ToolRL 题数与已有汇总不一致")
        else:
            warnings.warn("旧版 ToolRL 结果缺少批次信息和汇总，无法核对原始题数", stacklevel=2)
        return

    batch = results[0].get("eval_batch")
    if any(row.get("eval_batch") != batch for row in results):
        raise ValueError("ToolRL 结果混入了不同评测批次")
    if not isinstance(batch, dict) or not {"seed", "top_p", "max_tokens"} <= batch.keys():
        raise ValueError("ToolRL 评测批次信息不完整")
    if not isinstance(batch.get("run_id"), str) or not batch["run_id"].strip():
        raise ValueError("ToolRL 评测批次 ID 无效")
    if batch.get("num_examples") != len(results) or batch.get("ids_sha256") != digest:
        raise ValueError("ToolRL 结果与采样时的题目集合不一致，请检查是否缺行或换题")


def compute_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    """把一组逐条结果汇总成可对比的指标。"""

    def avg(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    all_gens = [gen for row in results for gen in row["generations"]]
    tool_gens = [gen for row in results if row["has_tool_call"] for gen in row["generations"]]
    resp_gens = [gen for row in results if not row["has_tool_call"] for gen in row["generations"]]
    return {
        "num_examples": len(results),
        "num_tool_examples": sum(bool(row["has_tool_call"]) for row in results),
        "reward_mean": avg([g["reward"] for g in all_gens]),
        "format_mean": avg([g["format_reward"] for g in all_gens]),
        "correct_mean": avg([g["correct_reward"] for g in tool_gens]),
        "format_pass_rate": avg([float(g["format_reward"] > 0) for g in all_gens]),
        "exact_match": avg([float(g["exact_match"]) for g in tool_gens]),
        "response_format_pass_rate": avg([float(g["format_reward"] > 0) for g in resp_gens]),
        "avg_gen_tokens": avg([float(g["num_tokens"]) for g in all_gens]),
    }


def saved_config(results: list[dict[str, Any]], summary_path: Path, metrics: dict[str, Any]) -> dict[str, Any]:
    """Recover the settings used to generate and score the saved rows."""
    if not results:
        raise ValueError("ToolRL 评测结果为空")
    config = results[0].get("eval_config")
    n = len(results[0]["generations"])
    if not n or any(len(row["generations"]) != n for row in results):
        raise ValueError("ToolRL 逐题回答数量不一致或为空")
    if any(row.get("eval_config") != config for row in results):
        raise ValueError("ToolRL 评测配置不一致，请检查是否混入不同批次的结果")

    # Older JSONL files only recorded the settings in the adjacent summary.
    if config is None:
        if not summary_path.exists():
            return dict.fromkeys(EVAL_FIELDS) | {"n": n}
        config = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or config.get("all") != metrics:
            raise ValueError("已有汇总与逐条结果的全量指标不一致，请核对文件")
    if not isinstance(config, dict) or not all(key in config for key in EVAL_FIELDS):
        raise ValueError("ToolRL 评测配置不完整，请核对文件")
    if config["n"] != n:
        raise ValueError(f"ToolRL 评测配置要求每题 {config['n']} 条回答，实际每题 {n} 条")
    return {key: config[key] for key in EVAL_FIELDS}


def summarize(results: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    """同时汇总全量结果和去掉脏样本后的干净子集。"""
    validate_batch(results, args.output.with_suffix(".summary.json"))
    excluded = load_excluded_ids(args.exclude_file)
    present = sorted(row["id"] for row in results if row["id"] in excluded)
    metrics = compute_metrics(results)
    config = saved_config(results, args.output.with_suffix(".summary.json"), metrics)
    return {
        **config,
        "excluded_ids": present,
        "all": metrics,
        "clean": compute_metrics([row for row in results if row["id"] not in excluded]),
    }


def write_summary(results: list[dict[str, Any]], args: argparse.Namespace) -> None:
    """计算汇总指标并写到逐条结果旁边的 .summary.json。"""
    summary = summarize(results, args)
    if "eval_batch" in results[0]:
        summary["eval_batch"] = results[0]["eval_batch"]
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"逐条结果: {args.output}\n汇总: {summary_path}")


async def evaluate(args: argparse.Namespace) -> None:
    """创建采样客户端，并发评测全部题目并落盘。"""
    if args.summarize_only:
        # 不重新采样，只用已有的逐条结果重新计算汇总（例如更新了排除列表之后）。
        with args.output.open(encoding="utf-8") as file:
            write_summary([json.loads(line) for line in file], args)
        return

    examples = load_examples(args.data)
    # Record the requested IDs before sampling, independently of the rows returned.
    ids = [example.id for example in examples[: args.limit if args.limit > 0 else None]]
    batch = {
        "run_id": uuid4().hex,
        "num_examples": len(ids),
        "ids_sha256": ids_digest(ids),
        "seed": args.seed,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
    }
    if args.limit > 0:
        examples = examples[: args.limit]
    if args.n < 1 or not examples:
        raise ValueError("ToolRL 需要非空评测集且 --n 至少为 1")
    service_client = trio.ServiceClient(
        display_name="agentic-rl-lab-toolrl-eval",
        description="ToolRL 评测会话：在留出测试集上评测基座模型或训练后的 sampler weights。",
    )
    sampling_client = await service_client.create_sampling_client_async(
        base_model=args.base_model,
        model_path=args.model_path,
    )
    tokenizer = sampling_client.get_tokenizer()
    semaphore = asyncio.Semaphore(args.concurrency)

    results: list[dict[str, Any]] = [{}] * len(examples)
    with tqdm(total=len(examples), desc="ToolRL eval", unit="example") as progress:

        async def run(index: int, example: ToolExample) -> None:
            results[index] = await evaluate_example(index, example, sampling_client, tokenizer, args, semaphore)
            results[index]["eval_batch"] = batch
            progress.update(1)

        await asyncio.gather(*(run(index, example) for index, example in enumerate(examples)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for row in results:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_summary(results, args)


if __name__ == "__main__":
    asyncio.run(evaluate(parse_args()))
