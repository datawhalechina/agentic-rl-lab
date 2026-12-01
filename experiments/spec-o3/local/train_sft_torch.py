"""以完整交错思考轨迹训练 Qwen3.5 LoRA，默认使用 Qwen3.5-4B。

从仓库根目录运行：

# 首次运行前登录；已登录可跳过。SwanLab 云端记录需要 SwanLab 登录。
uv run --project local swanlab login

uv run --project local python experiments/spec-o3/local/train_sft_torch.py

uv run --project local python experiments/spec-o3/local/train_sft_torch.py \
    --base-model Qwen/Qwen3.5-4B \
    --epochs 2 \
    --batch-size 4 \
    --learning-rate 2e-5 \
    --data-dir experiments/spec-o3/datasets/sft \
    --swanlab-mode online

默认读取 experiments/spec-o3/datasets/sft/ 中的训练集与验证集。
每个 epoch 验证后，在本地保存 adapter 和训练状态。
--base-model 同时选择 tokenizer、图像处理器和训练基模。
--model-revision 指定所选模型的 HF 文件版本，默认 main；模板沿用 Qwen3.5。
--project-name 指定 SwanLab 项目，--run-name 指定实验名称。
--swanlab-mode local 或 disabled 无需登录 SwanLab。
"""

import json
from pathlib import Path
import random
import sys

import torch
from transformers import AutoImageProcessor

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from importlib import import_module

parse_sft_args = import_module("experiments.spec-o3.local.config").parse_sft_args
from local.upstream import load_module
from local.tool_training import (
    datum_logprobs,
    datum_tensor,
    load_policy,
    make_run_config,
)
from local.torch_runtime import save_checkpoint
from local.tracking import TrainingLogger


def main(args):
    """构造图文监督样本，按批更新模型，每轮验证并保存 checkpoint。"""
    source = load_module("spec-o3", "train_sft.py")
    train = [
        json.loads(line)
        for line in (args.data_dir / "sft_train.jsonl").read_text().splitlines()
    ]
    val = [
        json.loads(line)
        for line in (args.data_dir / "sft_val.jsonl").read_text().splitlines()
    ]
    if not train or not val:
        raise ValueError("SFT 训练集与验证集均需包含数据")
    model, tokenizer = load_policy(args)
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
    config = make_run_config(args, model)
    rng, step = random.Random(args.seed), 0
    with TrainingLogger(args, config) as logger:
        for epoch in range(1, args.epochs + 1):
            rng.shuffle(train)
            for start in range(0, len(train), args.batch_size):
                datums, tokens = source.build_training_batch(
                    train[start : start + args.batch_size], tokenizer, processor
                )
                optimizer.zero_grad(set_to_none=True)
                nll = 0.0
                # weights 已按整批 assistant token 数归一化，物理拆分无需再次取均值。
                for datum in datums:
                    current = datum_logprobs(
                        model,
                        tokenizer,
                        datum,
                        chunk_size=args.logprob_chunk_size,
                        image_processor=processor,
                    )
                    weights = datum_tensor(datum, "weights", device=current.device)
                    loss = -(current * weights).sum()
                    loss.backward()
                    nll += float(loss.detach())
                optimizer.step()
                step += 1
                weight = sum(
                    float(datum.loss_fn_inputs["weights"].to_numpy().sum())
                    for datum in datums
                )
                logger.log(
                    {
                        "train/loss": nll / weight,
                        "train/assistant_tokens": tokens,
                        "train/epoch": epoch,
                    },
                    step=step,
                )
            val_nll, val_tokens = 0.0, 0.0
            with torch.no_grad():
                for row in val:
                    datum = source.build_sft_datum(row, tokenizer, processor)
                    current = datum_logprobs(
                        model,
                        tokenizer,
                        datum,
                        chunk_size=args.logprob_chunk_size,
                        image_processor=processor,
                    )
                    weights = datum_tensor(datum, "weights", device=current.device)
                    val_nll -= float((current * weights).sum())
                    val_tokens += float(weights.sum())
            logger.log({"val/loss": val_nll / val_tokens}, step=step)
            folder = args.output_dir / f"epoch-{epoch}"
            save_checkpoint(
                model,
                tokenizer,
                optimizer,
                folder,
                outer_step=step,
                optimizer_updates=step,
                data_cursor_consumed=epoch * len(train),
            )
            processor.save_pretrained(folder)


if __name__ == "__main__":
    main(parse_sft_args())
