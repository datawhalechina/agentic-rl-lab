"""Deep Research Bench 评测：先生成研究报告，再用 RACE 对照参考报告评分。

从仓库根目录运行：
uv run --project local python experiments/tournament-grpo/local/eval_torch.py generate
uv run --project local python experiments/tournament-grpo/local/eval_torch.py score

两个阶段都逐题写入 jsonl；同一命令重跑时会跳过已完成的题目。
"""

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import swanlab
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from local.tool_training import add_local_args, evaluation_sampler
from local.upstream import load_module

ResearchExample = load_module("tournament-grpo", "data.py").ResearchExample
transcript_text = load_module("tournament-grpo", "protocol.py").transcript_text
RACE_DIMS = load_module("tournament-grpo", "race.py").RACE_DIMS
RaceJudge = load_module("tournament-grpo", "race.py").RaceJudge
analyze_format = load_module("tournament-grpo", "reward.py").analyze_format
RolloutConfig = load_module("tournament-grpo", "rollout.py").RolloutConfig
rollout_batch = load_module("tournament-grpo", "rollout.py").rollout_batch
ResearchTools = load_module("tournament-grpo", "search.py").ResearchTools
BASE_DIR = Path(__file__).resolve().parent.parent
FINISH_REASONS = ("no_tool_call", "max_turns", "max_tool_calls", "max_response_tokens")


def load_jsonl(path: Path) -> list[dict]:
    """读取 JSONL 非空行；文件不存在时返回空列表。"""
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append_jsonl(file, record: dict) -> None:
    """向打开的文件追加一条 JSON 记录并刷新。"""
    file.write(json.dumps(record, ensure_ascii=False) + "\n")
    file.flush()


def write_json(path: Path, value: dict) -> None:
    """以缩进格式写入 UTF-8 JSON 文件。"""
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def digest(value: bytes) -> str:
    """返回输入字节的 SHA-256 十六进制摘要。"""
    return hashlib.sha256(value).hexdigest()


def file_identity(path: Path) -> str:
    """分块读取文件并返回其 SHA-256 摘要。"""
    hashed = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hashed.update(chunk)
    return hashed.hexdigest()


def model_identity(value: str | None) -> dict | None:
    """返回模型名或加载文件的内容摘要，排除训练状态和日志。"""
    if not value:
        return None
    path = Path(value).expanduser()
    if not path.exists():
        return {"name": value}
    if path.is_file():
        files = [path]
    else:
        adapter = (path / "adapter_config.json").is_file()
        names = {"adapter_config.json"} if adapter else {
            "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
            "tokenizer.model", "chat_template.jinja",
        }
        candidates = ("adapter_model.safetensors", "adapter_model.bin") if adapter else (
            "model.safetensors", "pytorch_model.bin",
        )
        files = [path / name for name in names if (path / name).is_file()]
        for name in candidates:
            weight = path / name
            index = path / (name + ".index.json")
            if weight.is_file():
                files.append(weight)
                break
            if index.is_file() and not adapter:
                shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
                files.extend([index, *(path / shard for shard in sorted(shards))])
                break
        files = sorted(files)
    return {"path": str(path.resolve()), "files": {
        str(p.relative_to(path)) if path.is_dir() else p.name: file_identity(p) for p in files
    }}


def check_identity(path: Path, identity: dict, records: list[dict], *, articles=None) -> None:
    """检查续跑记录的身份及文章摘要，匹配后写入当前身份。"""
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    current = {"identity": identity}
    if articles is not None:
        current["articles"] = {str(a["id"]): digest(json.dumps(a, sort_keys=True, ensure_ascii=False).encode()) for a in articles}
    if records:
        valid = isinstance(previous, dict) and previous.get("identity") == identity
        if articles is not None and valid:
            old = previous.get("articles", {})
            valid = all(str(r["id"]) in old and old[str(r["id"])] == current["articles"].get(str(r["id"])) for r in records)
        if not valid:
            raise ValueError("Resume identity missing or changed; use a new output directory.")
    write_json(path, current)


def check_task_scope(tasks: list[dict], records: list[dict]) -> None:
    """核对旧结果的题目 ID，拒绝当前选定范围之外的记录。"""
    selected_ids = {str(task["id"]) for task in tasks}
    if any(str(record["id"]) not in selected_ids for record in records):
        raise ValueError("已有结果包含当前题目范围以外的 ID，请使用新的输出目录。")


def path_name(value: str) -> str:
    """把模型名或远程权重路径转换成单层目录名。"""
    return re.sub("[^A-Za-z0-9._-]+", "--", value).strip("-")


def generation_metrics(records: list[dict]) -> dict[str, float]:
    """汇总非空轨迹记录的生成、工具调用和结束原因指标。"""
    count = len(records)
    calls = sum((len(r["tool_calls"]) for r in records))
    finishes = Counter((r["finish_reason"] for r in records))
    return {
        "eval/questions": count,
        "eval/answer_rate": sum((bool(r["article"]) for r in records)) / count,
        "eval/format_rate": sum((r["format"]["format_reward"] for r in records))
        / count,
        "eval/assistant_turns": sum((r["assistant_turns"] for r in records)) / count,
        "eval/response_tokens": sum((len(r["response_tokens"]) for r in records))
        / count,
        "eval/action_tokens": sum((sum(r["response_mask"]) for r in records)) / count,
        "eval/tool_calls": calls / count,
        "eval/tool_error_rate": sum((r["tool_errors"] for r in records))
        / max(calls, 1),
        **{
            f"eval/finish_{reason}": finishes[reason] / count
            for reason in FINISH_REASONS
        },
    }


def generate(args):
    """每题贪心生成 1 条带工具调用的轨迹，最终 <answer> 就是待评分的报告。"""
    tasks = load_jsonl(args.bench_dir / "query.jsonl")
    if args.limit:
        tasks = tasks[: args.limit]
    # 与模型加载入口一致：adapter 元数据选择基座，完整模型直接使用自身目录。
    merged = False
    if args.model_path:
        folder = Path(args.model_path)
        adapter_config = folder / "adapter_config.json"
        if adapter_config.is_file():
            metadata = json.loads(adapter_config.read_text(encoding="utf-8"))
            args.base_model = metadata["base_model_name_or_path"]
            args.revision = args.revision or metadata.get("revision")
        elif (folder / "config.json").is_file():
            args.base_model = str(folder)
            merged = True
    tools = ResearchTools.from_env(BASE_DIR / ".env")
    rollout = RolloutConfig(group_size=1, temperature=0.0, seed=args.seed)
    config = {
        "questions": len(tasks),
        "base_model": args.base_model,
        "model_path": args.model_path,
        "batch_size": args.batch_size,
        "rollout": asdict(rollout),
        "search_count": tools.search_count,
    }
    path = args.output_dir / "trajectories.jsonl"
    records = load_jsonl(path)
    articles = load_jsonl(args.output_dir / "articles.jsonl")
    check_task_scope(tasks, [*records, *articles])
    identity = {
        "query": file_identity(args.bench_dir / "query.jsonl"),
        "selected_tasks": digest(json.dumps(tasks, sort_keys=True, ensure_ascii=False).encode()),
        "selected_ids": [str(task["id"]) for task in tasks],
        "base_model": model_identity(args.base_model),
        "model_path": None if merged else model_identity(args.model_path),
        "revision": args.revision,
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "rollout": asdict(rollout),
        "search_count": tools.search_count,
        "reader_url_hash": digest(tools.jina_reader_base_url.encode()),
        "search_proxy_hash": digest((tools.search_proxy or "").encode()),
        "reader_proxy_hash": digest((tools.jina_proxy or "").encode()),
    }
    check_identity(args.output_dir / "generation-identity.json", identity, [*records, *articles])
    write_json(args.output_dir / "config.json", config)
    sampler, tokenizer = evaluation_sampler(args)
    done = {str(r["id"]) for r in records}
    swanlab.init(
        project="tournament-grpo",
        name=args.run_name,
        config=config,
        mode=args.swanlab_mode,
    )
    started = perf_counter()
    with (
        path.open("a", encoding="utf-8") as file,
        tqdm(
            total=len(tasks), initial=len(done), desc="Generate", unit="report"
        ) as progress,
    ):
        for offset in range(0, len(tasks), args.batch_size):
            batch = [
                t
                for t in tasks[offset : offset + args.batch_size]
                if str(t["id"]) not in done
            ]
            if not batch:
                continue
            examples = [
                ResearchExample(str(t["id"]), t["prompt"], [], "deep_research_bench")
                for t in batch
            ]
            trajectories = rollout_batch(
                sampler,
                tokenizer,
                tools,
                examples,
                replace(rollout, seed=args.seed + offset),
                lambda n: None,
            )
            for task, trajectory in zip(batch, trajectories, strict=True):
                text = transcript_text(
                    tokenizer, trajectory.prompt_tokens, trajectory.response_tokens
                )
                info = analyze_format(text)
                record = {
                    **asdict(trajectory),
                    "id": str(task["id"]),
                    "prompt": task["prompt"],
                    "language": task["language"],
                    "article": info["rollout_answer"],
                    "response_text": text,
                    "format": info,
                }
                append_jsonl(file, record)
                records.append(record)
                progress.update(1)
            swanlab.log(generation_metrics(records), step=len(records))
    with (args.output_dir / "articles.jsonl").open("w", encoding="utf-8") as file:
        for record in records:
            append_jsonl(
                file,
                {key: record[key] for key in ("id", "prompt", "language", "article")},
            )
    summary = {
        **generation_metrics(records),
        "eval/seconds_this_run": perf_counter() - started,
    }
    write_json(args.output_dir / "generation-summary.json", summary)
    swanlab.log(summary, step=len(records) + 1)
    print(json.dumps(summary, indent=2))


def score(args):
    """每份报告与同题参考报告一起交给裁判，按 `experiments/tournament-grpo/race.py` 的 RACE 规则计算相对分数。"""
    articles = load_jsonl(args.output_dir / "articles.jsonl")
    references = {
        r["prompt"]: r for r in load_jsonl(args.bench_dir / "reference.jsonl")
    }
    criteria = {r["prompt"]: r for r in load_jsonl(args.bench_dir / "criteria.jsonl")}
    judge = RaceJudge.from_env(BASE_DIR / ".env")
    score_dir = args.output_dir / "race" / path_name(judge.model)
    score_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "judge_url_hash": digest(judge.api_url.encode()),
        "judge_model": judge.model,
        "judge_concurrency": args.judge_concurrency,
    }
    path = score_dir / "race-results.jsonl"
    results = load_jsonl(path)
    identity = {
        "judge_url_hash": digest(judge.api_url.encode()),
        "judge_model": judge.model,
        "judge_max_tokens": judge.max_tokens,
        "reference": file_identity(args.bench_dir / "reference.jsonl"),
        "criteria": file_identity(args.bench_dir / "criteria.jsonl"),
        "prompts": {name: file_identity(BASE_DIR / "race_prompts" / name) for name in ("en.txt", "zh.txt")},
    }
    check_identity(score_dir / "score-identity.json", identity, results, articles=articles)
    write_json(score_dir / "score-config.json", config)
    done = {r["id"] for r in results}
    todo = [a for a in articles if a["id"] not in done]
    swanlab.init(
        project="tournament-grpo",
        name=f"{args.run_name}-{path_name(judge.model)}",
        config=config,
        mode=args.swanlab_mode,
    )
    with (
        ThreadPoolExecutor(max_workers=args.judge_concurrency) as pool,
        path.open("a", encoding="utf-8") as file,
        tqdm(
            total=len(articles), initial=len(done), desc="RACE", unit="report"
        ) as progress,
    ):
        futures = [
            pool.submit(judge.score, a, references[a["prompt"]], criteria[a["prompt"]])
            for a in todo
        ]
        try:
            for future in as_completed(futures):
                result = future.result()
                append_jsonl(file, result)
                results.append(result)
                progress.update(1)
                swanlab.log({"race/completed": len(results)}, step=len(results))
        except Exception:
            pool.shutdown(cancel_futures=True)
            raise
    summary = {
        f"race/{dim}": 100 * sum((r[dim] for r in results)) / len(results)
        for dim in (*RACE_DIMS, "overall_score")
    }
    summary["race/questions"] = len(results)
    write_json(score_dir / "race-summary.json", summary)
    swanlab.log(summary, step=len(results) + 1)
    print(json.dumps(summary, indent=2))


def parse_args():
    """解析评测阶段与模型参数，推导输出目录和运行名称。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "score"))
    parser.add_argument(
        "--bench-dir", type=Path, default=BASE_DIR / "datasets/deep_research_bench"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE_DIR / "outputs/drb",
        help="输出根目录，自动追加 policy 模型名和权重标识",
    )
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--model-path", help="本地 PEFT 或合并后的 HF 权重目录")
    parser.add_argument(
        "--checkpoint", type=Path, help="训练保存的 checkpoint-step-N.json"
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="只生成前 N 题；0 为全部 100 题"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--judge-concurrency", type=int, default=8, help="同时进行的 RACE 评分请求数"
    )
    parser.add_argument(
        "--run-name", help="SwanLab 运行名，默认包含 policy 模型、权重和阶段"
    )
    parser.add_argument(
        "--swanlab-mode", choices=("online", "offline", "disabled"), default="online"
    )
    add_local_args(parser, "tournament-grpo", evaluation=True)
    args = parser.parse_args()
    if args.checkpoint:
        checkpoint = json.loads(args.checkpoint.read_text())
        args.base_model = checkpoint["config"]["base_model"]
        args.model_path = checkpoint["sampler_path"]
    weights = path_name(args.model_path) if args.model_path else "base"
    model = path_name(args.base_model)
    args.output_dir = args.output_dir / model / weights
    args.run_name = args.run_name or f"{model}-{weights}-{args.stage}"
    return args


if __name__ == "__main__":
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "generate":
        generate(args)
    else:
        score(args)
    swanlab.finish()
