"""使用 verl FSDP2 在 GeoQA 上运行多模态 GRPO。

准备数据（仓库根目录）：

uv run --project local python experiments/vision-grpo/download-dataset.py

小规模测试：
uv run --project local torchrun --standalone --nproc_per_node=1 experiments/vision-grpo/local/train_verl.py \
    --steps 20 \
    --batch-size 8 \
    --group-size 8 \
    --max-tokens 1024 \
    --save-every 10 \
    --loss-reduction sum \
    --swanlab-mode online
"""

import asyncio
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
import sys

import torch.distributed as dist
from transformers import AutoImageProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from local.torch_runtime import parse_chapter_args, prepare_output
from local.sampling import make_torch_sampler
from local.tracking import TrainingLogger
from local.verl_worker import (
    build_worker,
    datum_batch,
    worker_metrics,
    sampling_context,
    save_worker_checkpoint,
)
from task import official, collect


def parse_args(argv=None):
    return parse_chapter_args("vision-grpo", backend="verl", argv=argv)


def main(args):
    """采集图文回答并构造训练批次，由 worker 更新并保存 checkpoint。"""
    worker = build_worker(args)
    tokenizer = worker.model_config.tokenizer
    image_processor = AutoImageProcessor.from_pretrained(
        args.base_model, revision=args.revision, backend="pil"
    )
    worker.model_config.processor.image_processor = image_processor
    sampler = make_torch_sampler(worker.engine.module, tokenizer, args, processor=image_processor)
    train_data = official.load_geoqa_train(
        args.dataset_dir.expanduser().resolve(), args.seed, args.max_samples
    )
    config = prepare_output(
        args,
        algorithm="vision-grpo",
        dataset="hz2475/geoQA",
        dataset_size=len(train_data),
        pytrio_version=version("pytrio"),
        enable_thinking=False,
    )
    log_context = (
        TrainingLogger(args, config) if dist.get_rank() == 0 else nullcontext(None)
    )
    last_saved = 0
    with log_context as logger:
        for step in range(args.steps):
            with sampling_context(worker, seed=args.seed + step * 7919):
                datums, metrics = asyncio.run(
                    collect(args, sampler, tokenizer, image_processor, train_data, step)
                )
            if datums:
                batch = datum_batch(
                    datums,
                    worker,
                    loss_kind="importance_sampling",
                    reduction=args.loss_reduction,
                )
                result = worker.train_batch(batch)
                metrics.update(
                    {
                        f"trainer/{key}": value
                        for key, value in worker_metrics(result).items()
                    }
                )
            if logger is not None:
                logger.log(metrics, step=step)
            if (
                args.save_weights
                and args.save_every > 0
                and (step + 1) % args.save_every == 0
            ):
                save_worker_checkpoint(
                    worker,
                    args.output_dir / f"global_step_{step + 1}" / "actor",
                    step=step + 1,
                )
                last_saved = step + 1
        if args.save_weights and last_saved != args.steps:
            save_worker_checkpoint(
                worker,
                args.output_dir / f"global_step_{args.steps}" / "actor",
                step=args.steps,
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    main(parse_args())
