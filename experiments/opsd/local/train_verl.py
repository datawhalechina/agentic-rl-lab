"""verl TrainingWorker 异步版 OPSD。

同一 step 内并发执行多个 problem 的 Student rollout 和 Teacher 打分。
optimizer 完成后再进入下一 step，保持 on-policy。
教师关闭学生的 LoRA，结合参考解答给同一份回答打分。

从仓库根目录运行。

测试:
uv run --project local bash experiments/opsd/local/run_verl.sh \
    --mode async \
    --steps 10 \
    --batch-size 4 \
    --group-size 1 \
    --max-tokens 1024 \
    --sample-size 100 \
    --save-every-steps 1 \
    --swanlab-mode disabled

正式：
uv run --project local bash experiments/opsd/local/run_verl.sh \
    --mode async \
    --steps 100 \
    --batch-size 32 \
    --group-size 1 \
    --max-tokens 1024 \
    --sample-size 0 \
    --save-every-steps 25 \
    --max-concurrency 32 \
    --swanlab-mode online
"""

import asyncio
import math
from contextlib import nullcontext
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch.distributed as dist

from common import (
    arguments,
    checkpoint_log,
    collect,
    metrics,
    sampling_params,
)
from local.distillation_ops import BaseTeacher
from local.sampling import make_torch_sampler
from local.torch_runtime import (
    run_metadata,
    seed_everything,
    snapshot_adapter,
    use_snapshot,
)
from local.tracking import TrainingLogger
from local.verl_worker import (
    build_worker,
    datum_batch,
    sampling_context,
    save_worker_checkpoint,
    worker_metrics,
)


async def train(source, args):
    """把学生轨迹和教师计算的逐 token 训练信号交给 verl worker。"""
    seed_everything(args.seed)
    dataset = source.load_training_dataset(args)
    total_steps = (
        math.ceil(len(dataset) / args.batch_size) if args.steps == 0 else args.steps
    )
    args.lora_target_modules = args.target_modules
    worker = build_worker(args)
    model, tokenizer = worker.engine.module, worker.model_config.tokenizer
    sampler = make_torch_sampler(model, tokenizer, args, device=next(model.parameters()).device)
    teacher = BaseTeacher(sampler, model)
    params = sampling_params(tokenizer, args)
    rank = dist.get_rank()
    config = (
        run_metadata(
            args,
            args.target_modules,
            dataset_size=len(dataset),
            total_steps=total_steps,
            teacher="fixed base model with privileged solution",
            objective="sampled-token reverse KL via importance_sampling",
            execution_backend="verl",
        )
        if rank == 0
        else {}
    )
    snapshot = None
    with TrainingLogger(args, config) if rank == 0 else nullcontext() as logger:
        for step in range(total_steps):
            started = time.perf_counter()
            rows = source.batch_for_step(
                dataset, step, args.batch_size, args.steps == 0
            )
            with sampling_context(worker, seed=args.seed):
                if snapshot is None or step % args.sampler_refresh_steps == 0:
                    snapshot = snapshot_adapter(model)
                with use_snapshot(model, snapshot):
                    rollouts = await collect(
                        source, sampler, teacher, tokenizer, rows, args, params
                    )
            datums = [datum for rollout in rollouts for datum in rollout.datums]
            if not datums:
                raise RuntimeError("本轮没有有效 OPSD completion")
            completion_tokens = sum(
                sum(item.completion_token_counts) for item in rollouts
            )
            batch = datum_batch(
                datums,
                worker,
                loss_kind="importance_sampling",
                reduction=args.loss_reduction,
                normalizer=(
                    completion_tokens if args.loss_reduction == "token_mean" else 1.0
                ),
                completion_lengths=[
                    count for item in rollouts for count in item.completion_token_counts
                ],
            )
            result = worker.train_batch(batch)
            completed = step + 1
            if logger is not None:
                logger.log(
                    {
                        **metrics(
                            args,
                            rows,
                            rollouts,
                            completed,
                            time.perf_counter() - started,
                        ),
                        **{
                            f"verl/{key}": value
                            for key, value in worker_metrics(result).items()
                        },
                    },
                    step=completed,
                )
            if completed == total_steps or (
                args.save_every_steps > 0 and completed % args.save_every_steps == 0
            ):
                folder = args.output_dir / f"step{completed:06d}"
                paths = save_worker_checkpoint(worker, folder, step=completed)
                if logger is not None:
                    logger.log(checkpoint_log(paths, completed), step=completed)


if __name__ == "__main__":
    asyncio.run(train(*arguments()))
