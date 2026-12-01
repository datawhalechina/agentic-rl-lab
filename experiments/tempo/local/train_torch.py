"""使用 PyTorch + TEMPO 在 ALFWorld 上做 macro-step 粒度的 actor-critic 训练。

训练分两阶段：
1. warm-up：完整轨迹 rollout，Monte Carlo return 作为 critic 的 value
   target（无需 bootstrap），只更新 critic；
2. TD 阶段：从 StateStore 取保存的 macro-step 起点续跑 H 轮，生成式
   critic 估终点价值，actor return = 段内奖励 + V̂(终点)，actor 与
   critic 的 Datum 合并成 batch 更新，非终局终点重新入库。

先从仓库根目录下载数据：

uv run --project local alfworld-download --data-dir experiments/tempo/datasets/alfworld

冒烟测试：
uv run --project local python experiments/tempo/local/train_torch.py \
    --warmup-updates 4 \
    --td-updates 4 \
    --warmup-games-per-batch 4 \
    --states-per-batch 4 \
    --branches 4 \
    --critic-samples 4 \
    --endpoint-samples 1 \
    --loss-reduction sum \
    --swanlab-mode disabled

正式训练：
uv run --project local python experiments/tempo/local/train_torch.py \
    --warmup-updates 4 --td-updates 40 \
    --loss-reduction sum \
    --swanlab-mode online
"""

from pathlib import Path
import sys
from time import perf_counter

import torch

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
from local.tool_training import ToolTextFallback
from local.tracking import TrainingLogger
from local.upstream import original_imports
from task import prepare


def parse_args(argv=None):
    return parse_chapter_args("tempo", argv=argv)


def main(args):
    """先训练 critic，再用 TD 分支更新 actor 和 critic，并维护起点集合。"""
    model, tokenizer = load_policy(args)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
    )
    sampler = ToolTextFallback(
        make_torch_sampler(model, tokenizer, args)
    )
    games, warmup, td = prepare(args)
    cursor = updates = 0
    total = args.warmup_updates + args.td_updates
    with TrainingLogger(
        args, prepare_output(args, tracking_tags=["alfworld", "tempo", "macro-step"])
    ) as logger:
        for step in range(total):
            started = perf_counter()
            warming_up = step < args.warmup_updates
            collector = warmup if warming_up else td
            with original_imports("tempo"):
                datums, metrics, continuation = collector.collect(
                    sampler,
                    tokenizer,
                    games,
                    cursor,
                    update_index=step,
                    seed_offset=step * 7919,
                )
            if datums:
                denominator = loss_denominator(datums, args.loss_reduction)
                optimizer.zero_grad(set_to_none=True)
                total_loss = 0.0
                # warm-up 只有 critic Datum；TD 的 actor 与 critic 合并更新。
                for datum in datums:
                    current, old, advantages = score_datum(
                        model,
                        tokenizer,
                        datum,
                        chunk_size=args.logprob_chunk_size,
                    )
                    loss = -((current - old).exp() * advantages).sum() / denominator
                    loss.backward()
                    total_loss += float(loss.detach())
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.grad_clip_norm or float("inf")
                )
                optimizer.step()
                updates += 1
                metrics.update(
                    {
                        "trainer/loss": total_loss,
                        "optimizer/grad_norm": float(grad_norm),
                    }
                )
            if warming_up:
                cursor += continuation
            else:
                # 即使本轮没有 Datum，也将已收集的非终局终点写入 StateStore。
                td.store.add(continuation)
                cursor += int(metrics["td/fresh_states"])
                metrics["td/store_size"] = float(len(td.store))
            metrics["time/update_seconds"] = perf_counter() - started
            logger.log(metrics, step=step)
            if (
                not warming_up
                and args.save_every > 0
                and (step + 1) % args.save_every == 0
            ):
                save_checkpoint(
                    model,
                    tokenizer,
                    optimizer,
                    args.output_dir / f"step-{step + 1}",
                    outer_step=step + 1,
                    optimizer_updates=updates,
                    data_cursor_consumed=cursor,
                )
        save_checkpoint(
            model,
            tokenizer,
            optimizer,
            args.output_dir / "final",
            outer_step=total,
            optimizer_updates=updates,
            data_cursor_consumed=cursor,
        )


if __name__ == "__main__":
    main(parse_args())
