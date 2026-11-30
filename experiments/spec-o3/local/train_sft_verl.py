"""以完整交错思考轨迹训练 Qwen3.5 LoRA，默认使用 Qwen3.5-4B。

从仓库根目录运行，启动脚本使用 torchrun 和 verl FSDP2：

# 首次运行前登录；已登录可跳过。SwanLab 云端记录需要 SwanLab 登录。
uv run --project local swanlab login

uv run --project local bash experiments/spec-o3/local/run_sft_verl.sh

uv run --project local bash experiments/spec-o3/local/run_sft_verl.sh \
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

from contextlib import nullcontext
import json
from pathlib import Path
import random
import sys

import torch.distributed as dist
from transformers import AutoImageProcessor

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from importlib import import_module

parse_sft_args = import_module("experiments.spec-o3.local.config").parse_sft_args
from local.upstream import load_module
from local.tool_training import make_run_config
from local.tracking import TrainingLogger
# 章内 local/verl_worker.py 定义 StageActorWorker；装配函数取自仓根
# local/verl_worker.py，用别名区分两者。
from local import verl_worker as shared_worker


def main(args):
    """构造图文监督批次并委托 verl worker 更新，记录并保存训练结果。"""
    args.lora_rank = args.rank
    args.grad_clip_norm = float("inf")
    worker = shared_worker.build_worker(args)
    source = load_module("spec-o3", "train_sft.py")
    tokenizer = worker.model_config.tokenizer
    processor = AutoImageProcessor.from_pretrained(
        args.base_model, revision=args.model_revision, backend="pil"
    )
    # 构造图像 chunk 与 worker 展开像素时使用同一预处理器。
    worker.model_config.processor.image_processor = processor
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
    config = (
        make_run_config(args, worker.engine.module, execution_backend="verl")
        if dist.get_rank() == 0
        else {}
    )
    dist.barrier()
    logging = TrainingLogger(args, config) if dist.get_rank() == 0 else nullcontext()
    rng, step = random.Random(args.seed), 0
    with logging as logger:
        for epoch in range(1, args.epochs + 1):
            rng.shuffle(train)
            for start in range(0, len(train), args.batch_size):
                datums, tokens = source.build_training_batch(
                    train[start : start + args.batch_size], tokenizer, processor
                )
                # weights 已除以全批 assistant token 数；原生 worker 拆分、反传并更新一次。
                batch = shared_worker.datum_batch(
                    datums, worker, loss_kind="cross_entropy", reduction="sum"
                )
                result = worker.train_batch(batch)
                stats = shared_worker.worker_metrics(result)
                step += 1
                if logger:
                    weight = sum(
                        float(datum.loss_fn_inputs["weights"].to_numpy().sum())
                        for datum in datums
                    )
                    logger.log(
                        {
                            "train/loss": stats["loss"] / weight,
                            "train/assistant_tokens": tokens,
                            "train/epoch": epoch,
                            **{f"backend/verl/{k}": v for k, v in stats.items()},
                        },
                        step=step,
                    )
            nll, total = 0.0, 0.0
            for start in range(0, len(val), args.batch_size):
                datums = [
                    source.build_sft_datum(row, tokenizer, processor)
                    for row in val[start : start + args.batch_size]
                ]
                tokens = sum(
                    float(d.loss_fn_inputs["weights"].to_numpy().sum()) for d in datums
                )
                result = worker.infer_batch(
                    shared_worker.datum_batch(
                        datums, worker, loss_kind="cross_entropy", reduction="sum"
                    )
                )
                nll += shared_worker.worker_metrics(result)["loss"]
                total += tokens
            if logger:
                logger.log({"val/loss": nll / total}, step=step)
            paths = shared_worker.save_worker_checkpoint(
                worker, args.output_dir / f"epoch-{epoch}", step=step
            )
            if dist.get_rank() == 0:
                processor.save_pretrained(Path(paths["sampler_weights"]))
                print(json.dumps(paths, ensure_ascii=False))


if __name__ == "__main__":
    main(parse_sft_args())
