"""判别决策模型的本地 LoRA masked SFT 训练：只在 marker 前一位置监督答案符号。

准备数据（仓库根目录）：
uv run --project local python experiments/pytrio-jev/00-prepare-data.py

小规模测试：
uv run --project local bash experiments/pytrio-jev/local/run_torch.sh \
    --max-samples 128 \
    --batch-size 16 \
    --epochs 1 \
    --save-every 0 \
    --swanlab-mode disabled

正式训练：
uv run --project local bash experiments/pytrio-jev/local/run_torch.sh \
    --epochs 2 \
    --batch-size 16 \
    --save-every 100 \
    --swanlab-mode online

换基座模型（experiment/weights 名字自动跟随）：
uv run --project local bash experiments/pytrio-jev/local/run_torch.sh --base-model Qwen/Qwen3.5-9B --epochs 2
"""

from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from common import training_arguments
from local.distillation_ops import datum_logprobs, objective_terms, supervised_count
from local.torch_runtime import load_student, run_metadata, save_local, seed_everything
from local.tracking import TrainingLogger


def train(source, args):
    """按完整批更新 marker 前一位置的答案预测，跳过不足一批的尾部。"""
    seed_everything(args.seed)
    records = source.load_jsonl(args.data)
    if args.max_samples > 0:
        records = records[: args.max_samples]
    if len(records) < args.batch_size:
        raise ValueError("训练记录数必须大于或等于 batch-size")
    model, tokenizer, optimizer, targets = load_student(args)
    encoder = source.Encoder(tokenizer)
    config = run_metadata(
        args,
        targets,
        algorithm="masked-sft",
        dataset="typed-decisions+toolace",
        dataset_size=len(records),
        execution_backend="torch",
    )
    step = last_saved = 0
    with TrainingLogger(args, config) as logger:
        for epoch in range(args.epochs):
            # 每个 epoch 原地打乱当前列表，丢弃最后不足 batch_size 的记录。
            random.Random(args.seed + epoch).shuffle(records)
            for start in range(0, len(records) - args.batch_size + 1, args.batch_size):
                datums = [
                    encoder.build_sft_datum(record)
                    for record in records[start : start + args.batch_size]
                ]
                tokens = supervised_count(datums)
                denominator = tokens if args.loss_reduction == "token_mean" else 1.0
                optimizer.zero_grad(set_to_none=True)
                numerator = 0.0
                for offset in range(0, len(datums), args.microbatch_size):
                    loss = 0
                    for datum in datums[offset : offset + args.microbatch_size]:
                        logprobs, fields = datum_logprobs(
                            model, datum, args.logprob_chunk_size
                        )
                        loss = (
                            loss
                            + objective_terms(
                                logprobs, fields, loss_fn="cross_entropy"
                            ).sum()
                        )
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError("JEV 损失非有限")
                    (loss / denominator).backward()
                    numerator += float(loss.detach())
                if any(p.grad is not None and not bool(torch.isfinite(p.grad).all())
                       for p in model.parameters() if p.requires_grad):
                    raise FloatingPointError("JEV 梯度非有限")
                optimizer.step()
                step += 1
                logger.log(
                    {
                        "loss": numerator / tokens,
                        "epoch": epoch,
                        "supervised_tokens": int(tokens),
                        "torch/loss_sum": numerator,
                    },
                    step=step,
                )
                if args.save_every > 0 and step % args.save_every == 0:
                    save_local(
                        model,
                        tokenizer,
                        optimizer,
                        args,
                        step,
                        tag=f"{args.weights_name}-step-{step}",
                    )
                    last_saved = step
            if last_saved != step:
                save_local(
                    model,
                    tokenizer,
                    optimizer,
                    args,
                    step,
                    tag=f"{args.weights_name}-step-{step}",
                )
                last_saved = step


if __name__ == "__main__":
    train(*training_arguments())
