"""使用 PyTorch 在 GeoQA 上运行多模态 GRPO。

准备数据（仓库根目录）：

uv run --project local python experiments/vision-grpo/download-dataset.py

小规模测试：
uv run --project local python experiments/vision-grpo/local/train_torch.py \
    --steps 20 \
    --batch-size 8 \
    --group-size 8 \
    --max-tokens 1024 \
    --save-every 10 \
    --loss-reduction sum \
    --swanlab-mode online
"""

import asyncio
from importlib.metadata import version
from pathlib import Path
import sys

import torch
from transformers import AutoImageProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from local.torch_runtime import (
    loss_denominator,
    load_policy,
    parse_chapter_args,
    prepare_output,
    save_checkpoint,
    score_datum,
)
from local.sampling import make_torch_sampler
from local.tracking import TrainingLogger
from task import official, collect


def parse_args(argv=None):
    return parse_chapter_args("vision-grpo", argv=argv)


def _all_finite(tensors):
    """检查张量是否都为有限值，空列表视为通过。"""
    if not tensors:
        return True
    return bool(torch.stack([torch.isfinite(value).all() for value in tensors]).all().item())


def _check_finite(model: torch.nn.Module, *, gradients: bool = False) -> None:
    """就地检查可训练参数或其梯度，非有限值在更新或保存前报错。"""
    tensors = [
        parameter.grad if gradients else parameter.detach()
        for parameter in model.parameters()
        if parameter.requires_grad and (not gradients or parameter.grad is not None)
    ]
    if not _all_finite(tensors):
        kind = "梯度" if gradients else "参数"
        raise RuntimeError(f"Vision-GRPO 出现非有限{kind}")


def _save(model, tokenizer, optimizer, output_dir, step, updates, batch_size):
    """保存指定步的适配器、优化器状态和已消费样本数。"""
    folder = output_dir / f"step-{step}"
    save_checkpoint(
        model,
        tokenizer,
        optimizer,
        folder,
        outer_step=step,
        optimizer_updates=updates,
        data_cursor_consumed=step * batch_size,
    )


def main(args):
    """采集 GeoQA 图文回答，更新策略并记录优化器更新和 checkpoint。"""
    model, tokenizer = load_policy(args)
    image_processor = AutoImageProcessor.from_pretrained(
        args.base_model, revision=args.revision, backend="pil"
    )
    sampler = make_torch_sampler(model, tokenizer, args, processor=image_processor)
    train_data = official.load_geoqa_train(
        args.dataset_dir.expanduser().resolve(), args.seed, args.max_samples
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        eps=args.adam_eps,
        weight_decay=0.0,
    )
    updates = last_saved = 0
    config = prepare_output(
        args,
        algorithm="vision-grpo",
        dataset="hz2475/geoQA",
        dataset_size=len(train_data),
        pytrio_version=version("pytrio"),
        enable_thinking=False,
    )
    with TrainingLogger(args, config) as logger:
        for step in range(args.steps):
            datums, metrics = asyncio.run(
                collect(args, sampler, tokenizer, image_processor, train_data, step)
            )
            if datums:
                denominator = loss_denominator(datums, args.loss_reduction)
                optimizer.zero_grad(set_to_none=True)
                total_loss = 0.0
                for datum in datums:
                    current, old, advantages = score_datum(
                        model,
                        tokenizer,
                        datum,
                        processor=image_processor,
                        chunk_size=args.logprob_chunk_size,
                    )
                    loss = -((current - old).exp() * advantages).sum() / denominator
                    loss.backward()
                    total_loss += float(loss.detach())
                _check_finite(model, gradients=True)
                _check_finite(model)
                optimizer.step()
                _check_finite(model)
                updates += 1
                metrics["trainer/loss"] = total_loss
            logger.log(metrics, step=step)
            if (
                args.save_weights
                and args.save_every > 0
                and (step + 1) % args.save_every == 0
            ):
                _save(
                    model,
                    tokenizer,
                    optimizer,
                    args.output_dir,
                    step + 1,
                    updates,
                    args.batch_size,
                )
                last_saved = step + 1
        if args.save_weights and last_saved != args.steps:
            _save(
                model,
                tokenizer,
                optimizer,
                args.output_dir,
                args.steps,
                updates,
                args.batch_size,
            )


if __name__ == "__main__":
    main(parse_args())
