"""中文医疗 reasoning SFT：medical-o1-reasoning-SFT-zh + verl + SwanLab。

训练格式：
- prompt 只包含 system + user，并用 chat template 加 generation prompt。
- assistant completion 由脚本构造成 <think>{Complex_CoT}</think> + Response。
- prompt token 不参与 loss，assistant completion token 和 EOS 参与 loss。
- checkpoint 同时保存训练状态和适配器，适配器用于后续 OPD 和评测。

小成本试跑（从仓库根目录运行）：
uv run --project local bash experiments/medical-opd/local/run_verl.sh sft \
    --sample-size 100 \
    --num-epochs 1 \
    --batch-size 2 \
    --max-length 2048 \
    --swanlab-mode disabled \
    --output-dir outputs/medical-sft-verl-smoke

正式训练：
uv run --project local bash experiments/medical-opd/local/run_verl.sh sft \
    --num-epochs 3 \
    --batch-size 16 \
    --max-length 2048 \
    --swanlab-mode online
"""

import math
from contextlib import nullcontext
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch.distributed as dist

from sft_common import arguments, checkpoint_log, metrics
from local.distillation_ops import supervised_count
from local.torch_runtime import run_metadata, seed_everything
from local.tracking import TrainingLogger
from local.verl_worker import (
    build_worker,
    datum_batch,
    save_worker_checkpoint,
    worker_metrics,
)


def train(source, args):
    """交由 verl worker 更新医疗 SFT 模型，并按保存配置写入 checkpoint。"""
    seed_everything(args.seed)
    examples = source.load_examples(args)
    args.lora_target_modules = args.target_modules
    worker = build_worker(args)
    tokenizer = worker.model_config.tokenizer
    processed = source.build_processed_examples(examples, tokenizer, args)
    stats = source.analyze_dataset_tokens(processed, len(examples))
    steps_per_epoch = math.ceil(len(processed) / args.batch_size)
    total_steps = args.num_epochs * steps_per_epoch
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    rank = dist.get_rank()
    config = (
        run_metadata(
            args,
            args.target_modules,
            dataset_size=len(processed),
            total_steps=total_steps,
            dataset_token_stats=stats,
            state_name=args.save_state_name,
            weights_name=args.save_weights_name,
            execution_backend="verl",
        )
        if rank == 0
        else {}
    )
    completed = last_saved = 0
    with TrainingLogger(args, config) if rank == 0 else nullcontext() as logger:
        for epoch in range(args.num_epochs):
            for batch in source.iter_epoch_batches(
                processed, args.batch_size, args.seed, epoch
            ):
                if completed >= total_steps:
                    break
                started = time.perf_counter()
                datums = [item.datum for item in batch]
                training_batch = datum_batch(
                    datums,
                    worker,
                    loss_kind="cross_entropy",
                    reduction=args.loss_reduction,
                )
                result = worker.train_batch(training_batch)
                values = worker_metrics(result)
                if logger is not None:
                    mean_loss = values["objective_sum"] / supervised_count(datums)
                    logger.log(
                        {
                            **metrics(
                                args,
                                batch,
                                mean_loss,
                                time.perf_counter() - started,
                                completed,
                                epoch,
                            ),
                            **{f"verl/{key}": value for key, value in values.items()},
                        },
                        step=completed,
                    )
                completed += 1
                if args.save_every_steps > 0 and completed % args.save_every_steps == 0:
                    tag = f"step{completed:06d}"
                    paths = save_worker_checkpoint(
                        worker, args.output_dir / tag, step=completed
                    )
                    if logger is not None:
                        logger.log(checkpoint_log(paths, tag), step=completed)
                    last_saved = completed
            if args.save_each_epoch and completed % steps_per_epoch == 0:
                tag = f"epoch{epoch + 1:03d}"
                paths = save_worker_checkpoint(
                    worker, args.output_dir / tag, step=completed
                )
                if logger is not None:
                    logger.log(checkpoint_log(paths, tag), step=completed)
                last_saved = completed
            if completed >= total_steps:
                break
        if last_saved != completed:
            tag = f"step{completed:06d}"
            paths = save_worker_checkpoint(
                worker, args.output_dir / tag, step=completed
            )
            if logger is not None:
                logger.log(checkpoint_log(paths, tag), step=completed)


if __name__ == "__main__":
    train(*arguments())
