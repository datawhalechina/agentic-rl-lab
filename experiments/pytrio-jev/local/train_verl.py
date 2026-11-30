"""判别决策模型的本地 LoRA masked SFT 训练：只在 marker 前一位置监督答案符号。

准备数据（仓库根目录）：
uv run --project local python experiments/pytrio-jev/00-prepare-data.py

verl 启动前设置共用项目的解释器：
export JEV_PYTHON="$(uv run --project local python -c 'import sys; print(sys.executable)')"

小规模测试：
uv run --project local bash experiments/pytrio-jev/local/run_verl.sh \
    --max-samples 128 \
    --batch-size 16 \
    --epochs 1 \
    --save-every 0 \
    --swanlab-mode disabled

正式训练：
uv run --project local bash experiments/pytrio-jev/local/run_verl.sh \
    --epochs 2 \
    --batch-size 16 \
    --save-every 100 \
    --swanlab-mode online

换基座模型（experiment/weights 名字自动跟随）：
uv run --project local bash experiments/pytrio-jev/local/run_verl.sh --base-model Qwen/Qwen3.5-9B --epochs 2
"""

import random
from contextlib import nullcontext
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch.distributed as dist
from verl.utils import tensordict_utils as tu

from common import training_arguments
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
    """按完整批构造稀疏监督标签，并由 verl worker 更新和保存模型。"""
    seed_everything(args.seed)
    records = source.load_jsonl(args.data)
    if args.max_samples > 0:
        records = records[: args.max_samples]
    if len(records) < args.batch_size:
        raise ValueError("训练记录数必须大于或等于 batch-size")
    args.lora_target_modules = args.target_modules
    worker = build_worker(args)
    # 每个 epoch 原地打乱后只训练完整批，尾部不足一批的记录丢弃。
    batches_per_epoch = (len(records) - args.batch_size) // args.batch_size + 1
    if batches_per_epoch < 1:
        raise RuntimeError("没有可训练的完整 batch：请增加训练记录或调小 batch-size")
    total_batches = args.epochs * batches_per_epoch
    encoder = source.Encoder(worker.model_config.tokenizer)
    rank = dist.get_rank()
    config = (
        run_metadata(
            args,
            args.target_modules,
            algorithm="masked-sft",
            dataset="typed-decisions+toolace",
            dataset_size=len(records),
            execution_backend="verl",
        )
        if rank == 0
        else {}
    )
    step = last_saved = 0
    with TrainingLogger(args, config) if rank == 0 else nullcontext() as logger:
        for epoch in range(args.epochs):
            random.Random(args.seed + epoch).shuffle(records)
            for start in range(0, len(records) - args.batch_size + 1, args.batch_size):
                datums = [
                    encoder.build_sft_datum(record)
                    for record in records[start : start + args.batch_size]
                ]
                tokens = supervised_count(datums)
                batch = datum_batch(
                    datums,
                    worker,
                    loss_kind="cross_entropy",
                    reduction=args.loss_reduction,
                )
                input_tokens = sum(tu.get(batch, "global_token_num"))
                # TrainingWorker 完成 microbatch forward/backward 与一次 optimizer update。
                result = worker.train_batch(batch)
                values = worker_metrics(result)
                step += 1
                if logger is not None:
                    logger.log(
                        {
                            "loss": values["objective_sum"] / tokens,
                            "epoch": epoch,
                            "supervised_tokens": int(tokens),
                            "training/input_tokens": int(input_tokens),
                            **{f"verl/{key}": value for key, value in values.items()},
                        },
                        step=step,
                    )
                if args.save_every > 0 and step % args.save_every == 0:
                    save_worker_checkpoint(
                        worker,
                        args.output_dir / f"{args.weights_name}-step-{step}",
                        step=step,
                    )
                    last_saved = step
            if last_saved != step:
                save_worker_checkpoint(
                    worker,
                    args.output_dir / f"{args.weights_name}-step-{step}",
                    step=step,
                )
                last_saved = step
    if step != total_batches:
        raise RuntimeError(f"计划执行 {total_batches} 个完整 batch，实际为 {step}")


if __name__ == "__main__":
    train(*training_arguments())
