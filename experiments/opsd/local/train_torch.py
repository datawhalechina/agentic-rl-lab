"""PyTorch 异步版 OPSD。

同一 step 内并发执行多个 problem 的 Student rollout 和 Teacher 打分。
optimizer 完成后再进入下一 step，保持 on-policy。
教师关闭学生的 LoRA，结合参考解答给同一份回答打分。

从仓库根目录运行。

测试:
uv run --project local bash experiments/opsd/local/run_torch.sh \
    --mode async \
    --steps 10 \
    --batch-size 4 \
    --group-size 1 \
    --max-tokens 1024 \
    --sample-size 100 \
    --save-every-steps 1 \
    --swanlab-mode disabled

正式：
uv run --project local bash experiments/opsd/local/run_torch.sh \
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
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from common import (
    arguments,
    checkpoint_log,
    collect,
    metrics,
    sampling_params,
)
from local.distillation_ops import datum_logprobs, objective_terms
from local.distillation_ops import BaseTeacher
from local.sampling import make_torch_sampler
from local.torch_runtime import (
    load_student,
    run_metadata,
    sampling_adapter_context,
    save_local,
    seed_everything,
    snapshot_adapter,
)
from local.tracking import TrainingLogger


async def train(source, args):
    """采集学生轨迹，用参考解答辅助教师评分，再更新并保存学生模型。"""
    seed_everything(args.seed)
    dataset = source.load_training_dataset(args)
    total_steps = (
        math.ceil(len(dataset) / args.batch_size) if args.steps == 0 else args.steps
    )
    model, tokenizer, optimizer, targets = load_student(args)
    sampler = make_torch_sampler(model, tokenizer, args)
    teacher = BaseTeacher(sampler, model)
    params = sampling_params(tokenizer, args)
    config = run_metadata(
        args,
        targets,
        dataset_size=len(dataset),
        total_steps=total_steps,
        teacher="fixed base model with privileged solution",
        objective="sampled-token reverse KL via importance_sampling",
        execution_backend="torch",
    )
    snapshot = None
    with TrainingLogger(args, config) as logger:
        for step in range(total_steps):
            started = time.perf_counter()
            snapshot_copied = False
            snapshot_started = time.perf_counter()
            if args.sampler_refresh_steps > 1 and (
                snapshot is None or step % args.sampler_refresh_steps == 0
            ):
                snapshot = snapshot_adapter(model)
                snapshot_copied = True
            snapshot_seconds = time.perf_counter() - snapshot_started
            rows = source.batch_for_step(
                dataset, step, args.batch_size, args.steps == 0
            )
            with sampling_adapter_context(
                model, snapshot, args.sampler_refresh_steps
            ):
                rollouts = await collect(
                    source, sampler, teacher, tokenizer, rows, args, params
                )
            datums = [datum for rollout in rollouts for datum in rollout.datums]
            if not datums:
                raise RuntimeError("本轮没有有效 OPSD completion")

            completion_tokens = sum(
                sum(item.completion_token_counts) for item in rollouts
            )
            denominator = (
                completion_tokens if args.loss_reduction == "token_mean" else 1.0
            )
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for start in range(0, len(datums), args.microbatch_size):
                loss = 0
                for datum in datums[start : start + args.microbatch_size]:
                    logprobs, fields = datum_logprobs(
                        model, datum, args.logprob_chunk_size
                    )
                    loss = (
                        loss
                        + objective_terms(
                            logprobs, fields, loss_fn="importance_sampling"
                        ).sum()
                        / denominator
                    )
                loss.backward()
                loss_sum += float(loss.detach())
            optimizer.step()

            completed = step + 1
            logger.log(
                {
                    **metrics(
                        args, rows, rollouts, completed, time.perf_counter() - started
                    ),
                    "torch/loss": loss_sum,
                    "sampling/snapshot_copied": float(snapshot_copied),
                    "sampling/snapshot_seconds": snapshot_seconds,
                },
                step=completed,
            )
            if completed == total_steps or (
                args.save_every_steps > 0 and completed % args.save_every_steps == 0
            ):
                paths = save_local(
                    model,
                    tokenizer,
                    optimizer,
                    args,
                    completed,
                    data_cursor=completed * args.batch_size,
                )
                checkpoint = checkpoint_log(paths, completed)
                logger.log(checkpoint, step=completed)


if __name__ == "__main__":
    asyncio.run(train(*arguments()))
