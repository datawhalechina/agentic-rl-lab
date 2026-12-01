"""用一套 verl TrainingWorker 训练入口对照 GRPO 与 DAPO。

快速接口试跑（短 completion 可能使整组退化并跳过更新，从仓库根目录运行）：

NPROC_PER_NODE=1 uv run --project local bash experiments/dapo/local/run_verl.sh \
    --algorithm dapo \
    --max-steps 10 \
    --groups-per-step 4 \
    --group-size 8 \
    --max-prompt-tokens 512 \
    --max-tokens 4096 \
    --overlong-cache 1024 \
    --swanlab-mode online
"""

from contextlib import nullcontext
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pytrio as trio
import torch.distributed as dist
from verl.utils import tensordict_utils as tu

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.dapo.local.common import (
    collect,
    diagnostics,
    make_cursor,
    parse_args,
    source,
    write_config,
)
from local.sampling import make_torch_sampler
from local.tracking import TrainingLogger, checkpoint_metrics
from local.verl_worker import (
    build_worker,
    datum_batch,
    sampling_context,
    save_worker_checkpoint,
    worker_metrics,
)


def dapo_loss(model_output, data, dp_group=None):
    """返回 clipped 策略损失标量和空指标字典。

    log_probs、旧 logprobs、advantages、loss_mask、sequence_scale 的
    values() 均为同序展平的 [N] token 向量。loss_mask 仅在回答 token 为 1，
    提示及 DP 补齐行不参与损失。GRPO 的 scale 为回答长度倒数，
    DAPO 为 1；对有效 token 加权求和，再除以整轮 loss_normalizer。
    GRPO 分母为回答数，DAPO 分母为回答 token 总数，均不随 microbatch 改变。
    乘 dp_size 抵消 DP 梯度平均；dp_group 由 worker 接口传入，此处不使用。
    """
    current = model_output["log_probs"].values()
    old = data["logprobs"].values().to(current)
    advantages = data["advantages"].values().to(current)
    mask = data["loss_mask"].values().to(current)
    scale = data["sequence_scale"].values().to(current)
    ratio = (current - old).exp()
    clipped = ratio.clamp(tu.get(data, "clip_low"), tu.get(data, "clip_high"))
    objective = (ratio * advantages).minimum(clipped * advantages)
    loss = (
        -(objective * mask * scale).sum()
        * int(tu.get(data, "dp_size", 1))
        / tu.get(data, "loss_normalizer")
    )
    return loss, {}


def training_batch(items, preset, worker):
    """将非空训练样本打包为按 rank 分片的 verl TensorDict。

    每条输入的 completion_mask 为 [L_i]，与 Datum 的输入/目标 token 对齐，
    回答位置为 1，提示位置为 0。sequence_scale 同为 [L_i]，
    在回答位置取 GRPO 的 1/completion_tokens 或 DAPO 的 1，其余为 0。
    datum_batch 保留变长行，构造 loss_mask，并将 DP 补齐行掩码置零。
    整轮分母取 GRPO 的样本数或 DAPO 的回答 token 总数，按 sum 归约，
    连同 clip 边界及 dp_size 交给 dapo_loss。
    """
    datums = []
    for item in items:
        scale = 1 / item.completion_tokens if preset.reduction == "sample" else 1.0
        fields = dict(item.datum.loss_fn_inputs)
        fields["completion_mask"] = item.completion_mask.astype(np.float32)
        fields["sequence_scale"] = (
            np.asarray(item.completion_mask, dtype=np.float32) * scale
        )
        datums.append(
            trio.Datum(model_input=item.datum.model_input, loss_fn_inputs=fields)
        )
    denominator = (
        len(items)
        if preset.reduction == "sample"
        else sum(item.completion_tokens for item in items)
    )
    return datum_batch(
        datums,
        worker,
        loss_kind="ppo",
        reduction="sum",
        normalizer=denominator,
        clip_low=preset.clip_low,
        clip_high=preset.clip_high,
    )


def main(args):
    """启动分布式 worker，组织采样、训练和 checkpoint 保存。"""
    chapter = source()
    preset = chapter.preset_for(args.algorithm)
    cursor, size = make_cursor(args)
    worker = build_worker(args, loss_fn=dapo_loss)
    rank = dist.get_rank()
    config = write_config(args, size, "verl") if rank == 0 else None
    dist.barrier()
    tokenizer = worker.model_config.tokenizer
    logger_context = TrainingLogger(args, config) if rank == 0 else nullcontext()
    with logger_context as logger:
        for step in range(args.max_steps):
            started = perf_counter()
            with sampling_context(worker, seed=args.seed + step) as model:
                sampler = make_torch_sampler(model, tokenizer, args)
                rollout, items = collect(sampler, tokenizer, cursor, args, step)
                metrics = diagnostics(model, items, preset, args.logprob_chunk_size)
            if items:
                output = worker.train_batch(training_batch(items, preset, worker))
                if rank == 0:
                    metrics.update(
                        {
                            "verl/" + key: value
                            for key, value in worker_metrics(output).items()
                        }
                    )
            metrics.update(
                chapter.rollout_metrics(
                    rollout, items, data_cursor_consumed=cursor.consumed
                )
            )
            metrics.update(
                {
                    "train/update_skipped": float(not items),
                    "train/learning_rate": args.learning_rate,
                }
            )
            if args.save_every and (step + 1) % args.save_every == 0:
                paths = save_worker_checkpoint(
                    worker,
                    args.output_dir / f"global_step_{step + 1}" / "actor",
                    step=step + 1,
                )
                metrics.update(checkpoint_metrics(paths))
            metrics["time/step_seconds"] = perf_counter() - started
            if logger is not None:
                logger.log(metrics, step=step)
        paths = save_worker_checkpoint(
            worker, args.output_dir / "final" / "actor", step=args.max_steps
        )
        if logger is not None:
            logger.log(checkpoint_metrics(paths, prefix="save"), step=args.max_steps)
    dist.destroy_process_group()


if __name__ == "__main__":
    main(parse_args(backend="verl"))
