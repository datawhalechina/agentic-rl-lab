"""同步版 OPD demo：ModelScope DeepMath-103K + verl + SwanLab。

核心逻辑是 on-policy distillation：
student 先采样，teacher 对 student 采样轨迹算 logprob，
reverse_kl = student_logprob - teacher_logprob，再用 -reverse_kl 做 advantage。

小成本试跑（从仓库根目录运行）：

uv run --project local bash experiments/general-opd/local/run_verl.sh \
    --mode sync \
    --steps 10 \
    --batch-size 4 \
    --group-size 4 \
    --max-tokens 512 \
    --sample-size 100 \
    --swanlab-mode disabled
"""

import asyncio
from contextlib import nullcontext
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch.distributed as dist

from common import arguments, collect, metrics, sampling_params
from local.distillation_ops import load_teacher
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
    """采集学生回答和教师评分，交给 verl worker 更新并保存。"""
    seed_everything(args.seed)
    dataset = source.load_deepmath(args)
    args.lora_target_modules = args.target_modules
    worker = build_worker(args)
    model, tokenizer = worker.engine.module, worker.model_config.tokenizer
    device = next(model.parameters()).device
    teacher_model, teacher_tokenizer = load_teacher(
        args.teacher_base_model, args.teacher_model_path, args
    )
    if tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
        raise ValueError("OPD 对同一 token ID 打分，student/teacher 词表必须一致")
    sampler = make_torch_sampler(model, tokenizer, args, device=device)
    teacher = make_torch_sampler(teacher_model, teacher_tokenizer, args, device=next(teacher_model.parameters()).device, role="teacher")
    params = sampling_params(tokenizer, args)
    rank = dist.get_rank()
    config = (
        run_metadata(
            args,
            args.target_modules,
            dataset_size=len(dataset),
            execution_backend="verl",
        )
        if rank == 0
        else {}
    )
    snapshot = None
    with TrainingLogger(args, config) if rank == 0 else nullcontext() as logger:
        for step in range(args.steps):
            started = time.perf_counter()
            rows = dataset.select(
                [
                    (step * args.batch_size + index) % len(dataset)
                    for index in range(args.batch_size)
                ]
            )
            with sampling_context(worker, seed=args.seed):
                if snapshot is None or step % args.sampler_refresh_steps == 0:
                    snapshot = snapshot_adapter(model)
                with use_snapshot(model, snapshot):
                    datums, reverse_kls, lengths = await collect(
                        source, sampler, teacher, tokenizer, rows, args, params
                    )
            if not datums:
                raise RuntimeError("本轮没有有效 completion")
            batch = datum_batch(
                datums,
                worker,
                loss_kind="importance_sampling",
                reduction=args.loss_reduction,
                normalizer=sum(lengths) if args.loss_reduction == "token_mean" else 1.0,
                completion_lengths=lengths,
            )
            result = worker.train_batch(batch)
            if logger is not None:
                values = metrics(
                    args, datums, reverse_kls, lengths, time.perf_counter() - started
                )
                if args.mode == "async":
                    values["train/step"] = step
                logger.log(
                    {
                        **values,
                        **{
                            f"verl/{key}": value
                            for key, value in worker_metrics(result).items()
                        },
                    },
                    step=step,
                )
        folder = args.output_dir / args.save_weights_name
        paths = save_worker_checkpoint(worker, folder, step=args.steps)
        if logger is not None:
            logger.log({"save/weights_path": paths["sampler_weights"]}, step=args.steps)


if __name__ == "__main__":
    asyncio.run(train(*arguments()))
