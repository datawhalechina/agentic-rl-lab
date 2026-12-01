"""使用 verl 在 text-only ALFWorld 上训练逐步决策策略。

先下载环境数据，再从仓库根目录启动一次最小训练：

uv run --project local alfworld-download \
    --data-dir "$PWD/experiments/alfworld/datasets/alfworld"

测试：

uv run --project local torchrun --standalone --nproc_per_node=1 \
    experiments/alfworld/local/train_verl.py \
    --max-steps 10 \
    --games-per-batch 4 \
    --group-size 8 \
    --save-every 5 \
    --loss-reduction sum \
    --swanlab-mode disabled \
    --output-dir outputs/alfworld-verl-trial

正式训练：

uv run --project local torchrun --standalone --nproc_per_node=1 \
    experiments/alfworld/local/train_verl.py \
    --max-steps 80 --games-per-batch 8 --group-size 8 \
    --save-every 20 --loss-reduction sum \
    --swanlab-mode online \
    --output-dir outputs/alfworld-verl
"""

from contextlib import nullcontext
from pathlib import Path
import sys
from time import perf_counter

import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from local.sampling import make_torch_sampler
from local.tool_training import ToolTextFallback
from local.torch_runtime import parse_chapter_args, prepare_output
from local.tracking import TrainingLogger
from local.verl_worker import (
    build_worker,
    datum_batch,
    worker_metrics,
    sampling_context,
    save_worker_checkpoint,
)
from experiments.alfworld.local.task import collect, prepare


def parse_args(argv=None):
    """解析章节 PPO 配置和 verl 后端的本地参数。"""
    return parse_chapter_args("alfworld", backend="verl", argv=argv)


def main(args):
    """初始化 worker，采集游戏轨迹、执行分片 PPO 更新并保存 checkpoint。"""
    worker = build_worker(args)
    tokenizer = worker.model_config.tokenizer
    sampler = ToolTextFallback(
        make_torch_sampler(worker.engine.module, tokenizer, args)
    )
    games, config = prepare(args)
    config_record = prepare_output(args, tracking_tags=["alfworld", "grpo"])
    log_context = (
        TrainingLogger(args, config_record)
        if dist.get_rank() == 0
        else nullcontext(None)
    )
    with log_context as logger:
        for step in range(args.max_steps):
            started = perf_counter()
            # 所有 rank 运行相同轨迹，生成期间固定这一轮的策略权重。
            with sampling_context(worker, seed=args.seed + step * 7919):
                datums, metrics = collect(args, sampler, tokenizer, games, config, step)
            if datums:
                batch = datum_batch(
                    datums,
                    worker,
                    loss_kind="ppo",
                    reduction=args.loss_reduction,
                    clip_low=args.ppo_clip_low,
                    clip_high=args.ppo_clip_high,
                )
                result = worker.train_batch(
                    batch
                )  # 原生 FSDP2 前向、反向、梯度裁剪与更新。
                metrics.update(
                    {
                        f"trainer/{key}": value
                        for key, value in worker_metrics(result).items()
                    }
                )
            if args.save_every > 0 and (step + 1) % args.save_every == 0:
                save_worker_checkpoint(
                    worker,
                    args.output_dir / f"global_step_{step + 1}" / "actor",
                    step=step + 1,
                )
            metrics["time/update_seconds"] = perf_counter() - started
            if logger is not None:
                logger.log(metrics, step=step)
        save_worker_checkpoint(
            worker, args.output_dir / "final" / "actor", step=args.max_steps
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main(parse_args())
