"""中文医疗 reasoning SFT：medical-o1-reasoning-SFT-zh + PyTorch + SwanLab。

训练格式：
- prompt 只包含 system + user，并用 chat template 加 generation prompt。
- assistant completion 由脚本构造成 <think>{Complex_CoT}</think> + Response。
- prompt token 不参与 loss，assistant completion token 和 EOS 参与 loss。
- checkpoint 同时保存训练状态和适配器，适配器用于后续 OPD 和评测。

小成本试跑（从仓库根目录运行）：
uv run --project local bash experiments/medical-opd/local/run_torch.sh sft \
    --sample-size 100 \
    --num-epochs 1 \
    --batch-size 2 \
    --max-length 2048 \
    --swanlab-mode disabled \
    --output-dir outputs/medical-sft-torch-smoke

正式训练：
uv run --project local bash experiments/medical-opd/local/run_torch.sh sft \
    --num-epochs 3 \
    --batch-size 16 \
    --max-length 2048 \
    --swanlab-mode online
"""

import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sft_common import arguments, checkpoint_log, metrics
from local.distillation_ops import datum_logprobs, objective_terms, supervised_count
from local.torch_runtime import (
    load_student,
    run_metadata,
    save_local,
    seed_everything,
)
from local.tracking import TrainingLogger


def train(source, args):
    """用医疗对话监督 assistant 回答和 EOS，并按保存配置写入训练状态。"""
    seed_everything(args.seed)
    examples = source.load_examples(args)
    model, tokenizer, optimizer, targets = load_student(args)
    processed = source.build_processed_examples(examples, tokenizer, args)
    stats = source.analyze_dataset_tokens(processed, len(examples))
    source.print_dataset_token_stats(stats)
    steps_per_epoch = math.ceil(len(processed) / args.batch_size)
    total_steps = args.num_epochs * steps_per_epoch
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    config = run_metadata(
        args,
        targets,
        dataset_size=len(processed),
        total_steps=total_steps,
        dataset_token_stats=stats,
        state_name=args.save_state_name,
        weights_name=args.save_weights_name,
        execution_backend="torch",
    )
    completed = last_saved = 0
    with TrainingLogger(args, config) as logger:
        for epoch in range(args.num_epochs):
            for batch in source.iter_epoch_batches(
                processed, args.batch_size, args.seed, epoch
            ):
                if completed >= total_steps:
                    break
                started = time.perf_counter()
                datums = [item.datum for item in batch]
                tokens = supervised_count(datums)
                denominator = tokens if args.loss_reduction == "token_mean" else 1.0
                optimizer.zero_grad(set_to_none=True)
                numerator = 0.0
                for start in range(0, len(datums), args.microbatch_size):
                    loss = 0
                    for datum in datums[start : start + args.microbatch_size]:
                        logprobs, fields = datum_logprobs(
                            model, datum, args.logprob_chunk_size
                        )
                        loss = (
                            loss
                            + objective_terms(
                                logprobs, fields, loss_fn="cross_entropy"
                            ).sum()
                        )
                    (loss / denominator).backward()
                    numerator += float(loss.detach())
                optimizer.step()
    # 图中的 loss 是受监督 token 的平均交叉熵。
                logger.log(
                    {
                        **metrics(
                            args,
                            batch,
                            numerator / tokens,
                            time.perf_counter() - started,
                            completed,
                            epoch,
                        ),
                        "torch/loss_sum": numerator,
                    },
                    step=completed,
                )
                completed += 1
                if args.save_every_steps > 0 and completed % args.save_every_steps == 0:
                    tag = f"step{completed:06d}"
                    paths = save_local(
                        model, tokenizer, optimizer, args, completed, tag=tag
                    )
                    logger.log(checkpoint_log(paths, tag), step=completed)
                    last_saved = completed
            if args.save_each_epoch and completed % steps_per_epoch == 0:
                tag = f"epoch{epoch + 1:03d}"
                paths = save_local(
                    model, tokenizer, optimizer, args, completed, tag=tag
                )
                logger.log(checkpoint_log(paths, tag), step=completed)
                last_saved = completed
            if completed >= total_steps:
                break
        if last_saved != completed:
            tag = f"step{completed:06d}"
            paths = save_local(model, tokenizer, optimizer, args, completed, tag=tag)
            logger.log(checkpoint_log(paths, tag), step=completed)


if __name__ == "__main__":
    train(*arguments())
