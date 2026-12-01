"""使用 verl PPO 在纯文本 ALFWorld 上训练 AgentOPSD。

下载 ALFWorld 数据后，从仓库根目录运行：

uv run --project local torchrun --standalone --nproc_per_node=1 experiments/agentopsd/local/train_verl.py \
    --max-steps 10 \
    --tasks-per-update 8 \
    --group-size 8 \
    --reshape-lambda 0.5 \
    --save-every 5 \
    --loss-reduction sum \
    --swanlab-mode disabled

同一个训练 step 中的 Student rollout、特权 Teacher 打分和旧策略对数概率始终共享
同一个冻结的策略快照。Student rollout 永远不会看到技能。
"""

from contextlib import nullcontext
from pathlib import Path
import sys
from time import perf_counter

import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from local.torch_runtime import parse_chapter_args, prepare_output
from local.sampling import make_torch_sampler
from local.tool_training import ToolTextFallback
from local.tracking import TrainingLogger
from local.verl_worker import (
    build_worker,
    datum_batch,
    worker_metrics,
    sampling_context,
    save_worker_checkpoint,
)
from task import prepare, collect, run_metadata


def parse_args(argv=None):
    """解析章节训练配置和 verl 后端的本地参数。"""
    return parse_chapter_args("agentopsd", backend="verl", argv=argv)


def main(args):
    """采集轨迹并分配教师评分，将有效 Datum 交给 worker 更新并保存。"""
    worker = build_worker(args)
    tokenizer = worker.model_config.tokenizer
    sampler = ToolTextFallback(
        make_torch_sampler(worker.engine.module, tokenizer, args)
    )
    games, config, skills = prepare(args)
    config_record = prepare_output(args, **run_metadata())
    log_context = (
        TrainingLogger(args, config_record)
        if dist.get_rank() == 0
        else nullcontext(None)
    )
    with log_context as logger:
        for step in range(args.max_steps):
            started = perf_counter()
            snapshot_started = perf_counter()
            # 所有 rank 运行相同轨迹，生成和教师打分期间权重保持不变。
            with sampling_context(worker, seed=args.seed + step * 7919):
                snapshot_seconds = perf_counter() - snapshot_started
                datums, metrics = collect(
                    args, sampler, tokenizer, games, config, skills, step
                )
            update_seconds = optimizer_seconds = checkpoint_seconds = 0.0
            if datums:
                batch = datum_batch(
                    datums,
                    worker,
                    loss_kind="ppo",
                    reduction=args.loss_reduction,
                    clip_low=args.ppo_clip_low,
                    clip_high=args.ppo_clip_high,
                )
                update_started = perf_counter()
                result = worker.train_batch(
                    batch
                )  # 原生 FSDP2 前向、反向、梯度裁剪与更新。
                update_seconds = perf_counter() - update_started
                optimizer_seconds = worker.engine.tutorial_optimizer_seconds
                metrics.update(
                    {
                        f"trainer/{key}": value
                        for key, value in worker_metrics(result).items()
                    }
                )
            if args.save_every > 0 and (step + 1) % args.save_every == 0:
                checkpoint_started = perf_counter()
                save_worker_checkpoint(
                    worker,
                    args.output_dir / f"global_step_{step + 1}" / "actor",
                    step=step + 1,
                )
                checkpoint_seconds = perf_counter() - checkpoint_started
            metrics.update(
                {
                    "time/snapshot_seconds": snapshot_seconds,
                    "time/forward_backward_seconds": update_seconds - optimizer_seconds,
                    "time/optimizer_seconds": optimizer_seconds,
                    "time/checkpoint_seconds": checkpoint_seconds,
                    "time/step_seconds": perf_counter() - started,
                }
            )
            if logger is not None:
                logger.log(metrics, step=step)
        save_worker_checkpoint(
            worker, args.output_dir / "final" / "actor", step=args.max_steps
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main(parse_args())
