"""在不注入技能的情况下评估 ALFWorld 基座模型或 AgentOPSD checkpoint。

从仓库根目录运行以下命令评估基座模型：

uv run --project local python experiments/agentopsd/local/eval_torch.py \
    --base-model Qwen/Qwen3.5-4B \
    --split all \
    --games-per-batch 16 \
    --output outputs/agentopsd-eval/base-qwen35-4b-eval.jsonl \
    --swanlab-mode disabled

使用训练脚本保存的适配器目录评估 checkpoint：

uv run --project local python experiments/agentopsd/local/eval_torch.py \
    --base-model Qwen/Qwen3.5-4B \
    --model-path '<本地 adapter 目录>' \
    --split all \
    --games-per-batch 16 \
    --output outputs/agentopsd-eval/checkpoint-eval.jsonl \
    --swanlab-mode disabled

"""

import json
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys
import tempfile

import swanlab

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from local.sampling import make_torch_sampler
from local.tool_training import ToolTextFallback, load_policy
from local.torch_runtime import parse_chapter_args
from local.upstream import load_module


def parse_args(argv=None):
    """解析 AgentOPSD 评测参数。"""
    return parse_chapter_args("agentopsd", entry="eval.py", argv=argv)


def installed_version(name):
    """返回包版本；包未安装时返回 ``unknown``。"""
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


@contextmanager
def open_output(args):
    """独占创建输出文件，或在评测成功后替换已有文件。"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite_output:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=args.output.parent, delete=False
        ) as file:
            temporary = Path(file.name)
            try:
                yield file
                file.close()
                temporary.replace(args.output)
            finally:
                temporary.unlink(missing_ok=True)
        return
    try:
        file = args.output.open("x", encoding="utf-8")
    except FileExistsError:
        raise SystemExit(
            f"评估输出已存在: {args.output}；如需覆盖请增加 --overwrite-output"
        ) from None
    with file:
        yield file


def main(args):
    """按指定划分评测轨迹，写入 JSONL 并记录指标；已有输出默认报错。"""
    if args.output.exists() and not args.overwrite_output:
        raise SystemExit(
            f"评估输出已存在: {args.output}；如需覆盖请增加 --overwrite-output"
        )

    official = load_module("agentopsd", "eval.py")
    model, tokenizer = load_policy(
        args, adapter=args.model_path, training=False
    )
    sampler = ToolTextFallback(
        make_torch_sampler(model, tokenizer, args)
    )
    selected_splits = (
        ["valid_seen", "valid_unseen"] if args.split == "all" else [args.split]
    )
    config = official.RolloutConfig(
        group_size=1,
        max_turns=args.max_turns,
        max_trajectory_tokens=args.max_trajectory_tokens,
        max_assistant_tokens=args.max_assistant_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        include_admissible_actions=args.include_admissible_actions,
        environment_asynchronous=args.environment_asynchronous,
    )
    swanlab.init(
        project=args.swanlab_project,
        experiment_name=args.run_name,
        mode=args.swanlab_mode,
        config=official.serializable_args(args),
        tags=["alfworld", "agentopsd", "skill-free", "evaluation", *selected_splits],
        job_type="eval",
    )
    all_metrics = {}
    try:
        with open_output(args) as file:
            for split in selected_splits:
                games = official.discover_games(args.data_root, split)
                if args.limit_per_split > 0:
                    games = games[: args.limit_per_split]
                trajectories = []
                for games_batch in official.chunks(games, args.games_per_batch):
                    batch = official.rollout_batch(
                        sampler, tokenizer, games_batch, config
                    )
                    trajectories.extend(batch.trajectories)
                    for trajectory in batch.trajectories:
                        record = official.trajectory_record(trajectory)
                        record.update(type="trajectory", evaluation_split=split)
                        file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    file.flush()
                all_metrics.update(official.split_metrics(trajectories, split))
            file.write(
                json.dumps(
                    {
                        "type": "summary",
                        "base_model": args.base_model,
                        "model_path": args.model_path,
                        "metrics": all_metrics,
                        "skill_free": True,
                        "pytrio_version": installed_version("pytrio"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            swanlab.log(all_metrics, step=0)
    except KeyboardInterrupt:
        swanlab.finish(state="aborted")
        raise
    except (Exception, SystemExit) as error:
        swanlab.finish(state="crashed", error=f"{type(error).__name__}: {error}")
        raise
    else:
        swanlab.finish()
    print(json.dumps(all_metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(parse_args())
