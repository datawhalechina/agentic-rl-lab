"""从 SFT 权重开始，用多轮工具轨迹进行 GRPO 训练。

从仓库根目录运行，首次使用先执行 uv run --project local swanlab login：

uv run --project local python experiments/spec-o3/local/train_rl_torch.py --state-path '<本地 SFT adapter 目录>'

uv run --project local python experiments/spec-o3/local/train_rl_torch.py \
    --state-path '<本地 SFT adapter 目录>' \
    --epochs 1 \
    --batch-size 8 \
    --group-size 8 \
    --learning-rate 1e-6 \
    --save-every 50 \
    --swanlab-mode online
"""

import asyncio
from importlib import import_module
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import torch
from peft import PeftConfig
from tqdm import tqdm
from transformers import AutoImageProcessor

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

parse_rl_args = import_module("experiments.spec-o3.local.config").parse_rl_args
from local.sampling import make_torch_sampler
from local.upstream import load_module
from local.tool_training import (
    datum_logprobs,
    datum_tensor,
    load_policy,
    load_optimizer_state,
    make_run_config,
)
from local.torch_runtime import save_checkpoint
from local.tracking import TrainingLogger


async def main(args):
    """加载 SFT 适配器，采集光谱工具轨迹，并按有效 token 更新策略。"""
    source = load_module("spec-o3", "train_rl.py")
    rows = [json.loads(line) for line in args.data.read_text().splitlines()]
    if not rows:
        raise ValueError("RL 数据为空，请运行 experiments/spec-o3/prepare_data.py")
    adapter_config = PeftConfig.from_pretrained(args.state_path)
    args.base_model = adapter_config.base_model_name_or_path
    model, tokenizer = load_policy(args, adapter=args.state_path)
    processor = AutoImageProcessor.from_pretrained(
        args.base_model, revision=args.model_revision, backend="pil"
    )
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-12,
        weight_decay=0.0,
    )
    if args.resume_optimizer:
        load_optimizer_state(optimizer, args.state_path)
        # optim_step 使用当前阶段的 Adam 参数，同时接续一、二阶动量。
        for group in optimizer.param_groups:
            group.update(
                lr=args.learning_rate, betas=(0.9, 0.95), eps=1e-12, weight_decay=0.0
            )
    sampler = make_torch_sampler(model, tokenizer, args, processor=processor)
    config = make_run_config(args, model)
    rng, step, updates = random.Random(args.seed), 0, 0
    with TrainingLogger(args, config) as logger:
        for epoch in range(1, args.epochs + 1):
            rng.shuffle(rows)
            for start in range(0, len(rows), args.batch_size):
                started = monotonic()
                batch = rows[start : start + args.batch_size]
                with tqdm(
                    total=len(batch) * args.group_size, desc="Rollout"
                ) as progress:
                    # 每批轨迹使用独立目录，Datum 在训练前已包含完整图片字节。
                    with TemporaryDirectory(prefix="spec-o3-images-") as work:
                        groups = await asyncio.gather(
                            *[
                                source.rollout_group(
                                    row,
                                    sampler,
                                    tokenizer,
                                    processor,
                                    Path(work) / str(index),
                                    args,
                                    seed=args.seed
                                    + (step * args.batch_size + index)
                                    * (args.group_size + 1)
                                    * args.max_turns,
                                    progress=progress,
                                )
                                for index, row in enumerate(batch)
                            ]
                        )
                        samples, metrics = source.build_training_samples(
                            groups, args.format_penalty
                        )
                optimizer.zero_grad(set_to_none=True)
                loss_value = 0.0
                if samples:
                    total_tokens = sum(count for _, count in samples)
                    for datum, _ in samples:
                        current = datum_logprobs(
                            model,
                            tokenizer,
                            datum,
                            chunk_size=args.logprob_chunk_size,
                            image_processor=processor,
                        )
                        old = datum_tensor(datum, "logprobs", device=current.device)
                        advantage = datum_tensor(
                            datum, "advantages", device=current.device
                        )
                        ratio = (current - old).exp()
                        objective = torch.minimum(
                            ratio * advantage,
                            ratio.clamp(1 - args.clip_ratio, 1 + args.clip_ratio)
                            * advantage,
                        )
                        # 仅有效组的 assistant token 进入全批分母。
                        loss = -objective.sum() / total_tokens
                        loss.backward()
                        loss_value += float(loss.detach())
                    optimizer.step()
                    updates += 1
                    metrics["trainer/loss_mean"] = loss_value
                step += 1
                metrics.update(
                    {
                        "train/epoch": epoch,
                        "train/updates": updates,
                        "time/batch_seconds": monotonic() - started,
                    }
                )
                logger.log(metrics, step=step)
                if args.save_every and step % args.save_every == 0:
                    save_checkpoint(
                        model,
                        tokenizer,
                        optimizer,
                        args.output_dir / f"step-{step}",
                        outer_step=step,
                        optimizer_updates=updates,
                        data_cursor_consumed=(epoch - 1) * len(rows)
                        + start
                        + len(batch),
                    )
            folder = args.output_dir / f"epoch-{epoch}"
            save_checkpoint(
                model,
                tokenizer,
                optimizer,
                folder,
                outer_step=step,
                optimizer_updates=updates,
                data_cursor_consumed=epoch * len(rows),
            )
            processor.save_pretrained(folder)


if __name__ == "__main__":
    asyncio.run(main(parse_rl_args()))
