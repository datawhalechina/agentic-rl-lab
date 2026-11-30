"""用同一套搜索环境评测 base model 或 Search-R1 checkpoint。

从仓库根目录评测 Base Model：
uv run --project local python experiments/search-r1/local/eval_torch.py \
    --batch-size 16 \
    --output experiments/search-r1/eval_result/eval_results_base.jsonl

评测训练后的 checkpoint：
uv run --project local python experiments/search-r1/local/eval_torch.py \
    --batch-size 16 \
    --model-path '<本地 adapter 目录>' \
    --output experiments/search-r1/eval_result/eval_results_checkpoint.jsonl
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from local.tool_training import add_local_args, evaluation_sampler
from local.model_identity import evaluation_identity
from local.upstream import load_module

SearchExample = load_module("search-r1", "data.py").SearchExample
load_examples = load_module("search-r1", "data.py").load_examples
RolloutConfig = load_module("search-r1", "rollout.py").RolloutConfig
Trajectory = load_module("search-r1", "rollout.py").Trajectory
rollout_batch = load_module("search-r1", "rollout.py").rollout_batch
DEEPSEEK_SEARCH_ENDPOINT = load_module(
    "search-r1", "search.py"
).DEEPSEEK_SEARCH_ENDPOINT
SEARCH_BACKENDS = load_module("search-r1", "search.py").SEARCH_BACKENDS
SearchClient = load_module("search-r1", "search.py").SearchClient
create_search_client = load_module("search-r1", "search.py").create_search_client
resolve_search_concurrency = load_module(
    "search-r1", "search.py"
).resolve_search_concurrency
resolve_search_timeout = load_module("search-r1", "search.py").resolve_search_timeout
EVAL_DATA_PATH = Path(__file__).resolve().parent.parent / "datasets" / "dev.jsonl"
EVAL_RESULT_DIR = Path(__file__).resolve().parent.parent / "eval_result"
EXPECTED_EVAL_SIZE = 70


def mean(values: list[float]) -> float:
    """计算列表均值，空列表返回零。"""
    return sum(values) / len(values) if values else 0.0


def chunks(examples: list[SearchExample], size: int) -> list[list[SearchExample]]:
    """把评测问题切成适合并发采样的小批次。"""
    return [examples[index : index + size] for index in range(0, len(examples), size)]


def trajectory_record(trajectory: Trajectory) -> dict[str, Any]:
    """把一条评测轨迹转成可复查的 JSON 记录。"""
    return {
        "type": "trajectory",
        "id": trajectory.example.id,
        "question": trajectory.example.question,
        "answers": trajectory.example.answers,
        "data_source": trajectory.example.data_source,
        "final_text": trajectory.final_text,
        "reward": trajectory.reward,
        "exact_match": trajectory.exact_match,
        "valid_format": trajectory.valid_format,
        "search_calls": trajectory.search_calls,
        "assistant_turns": len(trajectory.turns),
    }


def evaluation_metrics(
    trajectories: list[Trajectory], search_client: SearchClient
) -> dict[str, float]:
    """计算各数据源 EM、宏平均和搜索辅助指标。"""
    by_source: dict[str, list[Trajectory]] = defaultdict(list)
    for trajectory in trajectories:
        by_source[trajectory.example.data_source].append(trajectory)
    metrics: dict[str, float] = {}
    source_scores: list[float] = []
    for source, items in sorted(by_source.items()):
        score = mean([float(item.exact_match) for item in items])
        metrics[f"em/{source}"] = score
        source_scores.append(score)
    metrics.update(
        {
            "em/macro": mean(source_scores),
            "format/rate": mean([float(item.valid_format) for item in trajectories]),
            "rollout/search_calls": mean(
                [float(item.search_calls) for item in trajectories]
            ),
            "rollout/no_search_rate": mean(
                [float(item.search_calls == 0) for item in trajectories]
            ),
            "rollout/turns": mean([float(len(item.turns)) for item in trajectories]),
        }
    )
    metrics.update(search_client.stats.metrics())
    return metrics


def summary_record(
    args: argparse.Namespace, trajectories: list[Trajectory], metrics: dict[str, float]
) -> dict[str, Any]:
    """把本次评测配置和最终汇总指标转成 JSONL 的末行记录。"""
    return {
        "type": "summary",
        "requested_base_model": args.requested_base_model,
        "resolved_revision": args.revision,
        "base_source_identity": args.base_source_identity,
        "evaluation_config": {
            name: getattr(args, name, None)
            for name in (
                "temperature",
                "top_p",
                "seed",
                "max_search_calls",
                "max_assistant_turns",
                "max_trajectory_tokens",
                "max_assistant_tokens",
                "max_tool_response_tokens",
            )
        },
        "base_model": args.base_model,
        "model_path": args.model_path,
        "search_backend": args.search_backend,
        "search_concurrency": args.search_concurrency,
        "search_timeout": args.search_timeout,
        "search_api": (
            DEEPSEEK_SEARCH_ENDPOINT if args.search_backend == "deepseek" else None
        ),
        "search_count": (
            args.search_count if args.search_backend == "deepseek" else None
        ),
        "search_need_content": False if args.search_backend == "deepseek" else None,
        "search_text_field": "snippet" if args.search_backend == "deepseek" else None,
        "evaluated_examples": len(trajectories),
        "metrics": metrics,
    }


def parse_args() -> argparse.Namespace:
    """解析评测模型、输出和 rollout 参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="最多评测多少道题；0 表示评测固定评测集中的全部 70 道题",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="每批同时推进的评测问题数；模型采样和不同轨迹的搜索均可并发",
    )
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B", help="本地基模")
    parser.add_argument("--model-path", help="本地 PEFT 权重目录；留空评测基模")
    parser.add_argument(
        "--output",
        type=Path,
        default=EVAL_RESULT_DIR / "eval_results.jsonl",
        help="逐题评测结果的 JSONL 输出路径；已有文件会被覆盖",
    )
    parser.add_argument(
        "--max-search-calls",
        type=int,
        default=4,
        help="每条评测轨迹最多调用搜索工具的次数",
    )
    parser.add_argument(
        "--search-backend",
        choices=SEARCH_BACKENDS,
        default="deepseek",
        help="搜索后端：deepseek 官方 Search API，wikipedia 免费免密钥",
    )
    parser.add_argument(
        "--search-concurrency",
        type=int,
        default=None,
        help="不同轨迹之间的搜索并发；默认 deepseek=16、wikipedia=3",
    )
    parser.add_argument(
        "--search-count",
        type=int,
        choices=range(1, 51),
        default=3,
        metavar="1-50",
        help="DeepSeek Search 返回的网页条数；wikipedia 后端固定返回 Top 3",
    )
    parser.add_argument(
        "--search-timeout",
        type=float,
        default=None,
        help="单次搜索的超时秒数；默认 deepseek=60、wikipedia=15",
    )
    parser.add_argument(
        "--max-assistant-turns",
        type=int,
        default=6,
        help="每条评测轨迹最多生成的 assistant 回合数",
    )
    parser.add_argument(
        "--max-trajectory-tokens",
        type=int,
        default=8192,
        help="整条评测轨迹允许使用的最大 token 数",
    )
    parser.add_argument(
        "--max-assistant-tokens",
        type=int,
        default=1024,
        help="单个 assistant 回合最多生成的 token 数",
    )
    parser.add_argument(
        "--max-tool-response-tokens",
        type=int,
        default=1024,
        help="单次搜索结果最多保留的 token 数",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="评测采样温度；默认 0.0，尽量使用确定性生成",
    )
    parser.add_argument(
        "--top-p", type=float, default=1.0, help="评测核采样的累积概率阈值"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="评测 rollout 使用的随机种子"
    )
    add_local_args(parser, "search-r1", evaluation=True)
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """在固定 70 题评测集上运行 evaluator。"""
    args.search_concurrency = resolve_search_concurrency(
        args.search_backend, args.search_concurrency
    )
    args.search_timeout = resolve_search_timeout(
        args.search_backend, args.search_timeout
    )
    search_client = create_search_client(
        args.search_backend,
        Path(__file__).resolve().parent.parent / ".env",
        count=args.search_count,
        timeout=args.search_timeout,
    )
    examples = load_examples(EVAL_DATA_PATH)
    if len(examples) != EXPECTED_EVAL_SIZE:
        raise ValueError(
            f"固定评测集应包含 {EXPECTED_EVAL_SIZE} 条，实际为 {len(examples)} 条；请重新运行 prepare_data.py"
        )
    if args.limit > 0:
        examples = examples[: args.limit]
    if not examples:
        raise ValueError("评测数据为空，请先运行 prepare_data.py")
    args.requested_base_model = args.base_model
    args.base_source_identity = evaluation_identity(args)
    sampling_client, tokenizer = evaluation_sampler(args)
    config = RolloutConfig(
        group_size=1,
        max_search_calls=args.max_search_calls,
        max_assistant_turns=args.max_assistant_turns,
        max_trajectory_tokens=args.max_trajectory_tokens,
        max_assistant_tokens=args.max_assistant_tokens,
        max_tool_response_tokens=args.max_tool_response_tokens,
        search_concurrency=args.search_concurrency,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    trajectories: list[Trajectory] = []
    batches = chunks(examples, args.batch_size)
    with args.output.open("w", encoding="utf-8") as file:
        with tqdm(
            total=len(examples), desc="Total eval", unit="question", position=0
        ) as total_progress:
            for batch_index, batch in enumerate(batches, 1):
                with tqdm(
                    total=len(batch),
                    desc=f"Batch {batch_index}/{len(batches)}",
                    unit="question",
                    position=1,
                    leave=False,
                ) as batch_progress:

                    def update_progress(completed: int) -> None:
                        """同时推进当前 batch 和整个评测集的进度条。"""
                        batch_progress.update(completed)
                        total_progress.update(completed)

                    batch_trajectories = rollout_batch(
                        sampling_client,
                        tokenizer,
                        search_client,
                        batch,
                        config,
                        progress_callback=update_progress,
                    )
                trajectories.extend(batch_trajectories)
                for trajectory in batch_trajectories:
                    file.write(
                        json.dumps(trajectory_record(trajectory), ensure_ascii=False)
                        + "\n"
                    )
                total_progress.set_postfix(completed=len(trajectories))
        metrics = evaluation_metrics(trajectories, search_client)
        file.write(
            json.dumps(summary_record(args, trajectories, metrics), ensure_ascii=False)
            + "\n"
        )
    print(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True))
    print(f"Saved predictions: {args.output}")


if __name__ == "__main__":
    main(parse_args())
