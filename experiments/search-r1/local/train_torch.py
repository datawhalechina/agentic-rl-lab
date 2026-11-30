"""使用 PyTorch 和可切换搜索后端训练 Qwen3.5-4B Search-R1。

从仓库根目录使用 DeepSeek Search 进行正式训练：
uv run --project local python experiments/search-r1/local/train_torch.py \
    --max-steps 100 \
    --questions-per-batch 8 \
    --group-size 8 \
    --save-every 50 \
    --base-model Qwen/Qwen3.5-4B \
    --search-backend deepseek \
    --run-name search-r1-qwen35-4b-deepseek-100steps \
    --swanlab-mode online

使用 DeepSeek Search 进行小规模训练：
uv run --project local python experiments/search-r1/local/train_torch.py \
    --max-steps 30 \
    --questions-per-batch 8 \
    --group-size 8 \
    --save-every 10 \
    --base-model Qwen/Qwen3.5-4B \
    --search-backend deepseek \
    --run-name search-r1-qwen35-4b-deepseek \
    --swanlab-mode online

使用 Wikipedia 进行无需搜索 API Key 的小规模训练：
uv run --project local python experiments/search-r1/local/train_torch.py \
    --max-steps 20 \
    --questions-per-batch 8 \
    --group-size 8 \
    --save-every 5 \
    --base-model Qwen/Qwen3.5-4B \
    --search-backend wikipedia \
    --run-name search-r1-qwen35-4b-wikipedia \
    --swanlab-mode online
"""

import argparse
from importlib import import_module
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

parse_args = import_module("experiments.search-r1.local.config").parse_args
from local.sampling import make_torch_sampler
from local.upstream import load_module
from local.tool_training import (
    datum_logprobs,
    datum_tensor,
    load_policy,
    load_optimizer_state,
    make_run_config,
    ToolTextFallback,
)
from local.torch_runtime import save_checkpoint
from local.tracking import TrainingLogger
from local.model_identity import resolve_revision


def validate_resume(args: argparse.Namespace) -> None:
    """核对本地状态的模型和 Adam 参数，避免加载后悄悄覆盖新参数。"""
    if not args.resume_state:
        return
    checkpoint = Path(args.resume_state)
    if not (checkpoint / "training_state.pt").is_file():
        raise FileNotFoundError(checkpoint / "training_state.pt")
    previous = json.loads((checkpoint.parent / "run_config.json").read_text())
    for name in (
        "base_model", "lora_rank", "lora_alpha", "target_modules",
        "learning_rate", "beta1", "beta2",
    ):
        if previous.get(name) != getattr(args, name, None):
            raise ValueError(f"--resume-state 的 {name} 与本次参数不一致")
    saved_version = previous.get("model_revision_resolved") or previous.get("revision")
    if saved_version is None and not Path(args.base_model).is_dir():
        raise ValueError("--resume-state 缺少已保存的基座版本")
    saved_revision = resolve_revision(args.base_model, saved_version)
    requested_revision = (
        resolve_revision(args.base_model, args.revision)
        if args.revision is not None else saved_revision
    )
    if saved_revision != requested_revision:
        raise ValueError("--resume-state 的 revision 与本次参数不一致")
    args.revision = saved_revision


def main(args: argparse.Namespace) -> None:
    """采集检索轨迹，跳过整批零优势的更新，并保存策略。"""
    validate_resume(args)
    source = load_module("search-r1", "train.py")
    args.search_concurrency = source.resolve_search_concurrency(
        args.search_backend, args.search_concurrency
    )
    args.search_timeout = source.resolve_search_timeout(
        args.search_backend, args.search_timeout
    )
    search = source.create_search_client(
        args.search_backend,
        Path(source.__file__).parent / ".env",
        count=args.search_count,
        timeout=args.search_timeout,
    )
    examples = source.shuffled_examples(args.data, args.seed)
    if args.max_train_samples > 0:
        examples = examples[: args.max_train_samples]
    if not examples:
        raise ValueError("训练数据为空，请运行 experiments/search-r1/prepare_data.py")
    model, tokenizer = load_policy(args, adapter=args.resume_state)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        eps=1e-12,
        weight_decay=0.0,
    )
    if args.resume_state:
        load_optimizer_state(optimizer, args.resume_state)
    # 恢复权重、Adam 和 Torch RNG；本次外层步数及数据位置仍从零开始。
    updates = 0
    sampler = ToolTextFallback(
        make_torch_sampler(model, tokenizer, args)
    )
    rollout_config = source.RolloutConfig(
        **{key: getattr(args, key) for key in source.RolloutConfig.__dataclass_fields__}
    )
    config = make_run_config(args, model)
    with TrainingLogger(args, config) as logger:
        for step in range(args.max_steps):
            started = perf_counter()
            batch = source.take_batch(
                examples, step * args.questions_per_batch, args.questions_per_batch
            )
            trajectories = source.rollout_batch(
                sampler, tokenizer, search, batch, rollout_config
            )
            datums = [source.build_datum(trajectory) for trajectory in trajectories]
            metrics = source.rollout_metrics(trajectories, datums, len(batch))
            skipped = not any(trajectory.advantage != 0 for trajectory in trajectories)
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            if not skipped:
                # 每条轨迹只影响物理显存；分母始终是这轮完整 rollout 的轨迹数。
                for datum in datums:
                    current = datum_logprobs(
                        model, tokenizer, datum, chunk_size=args.logprob_chunk_size
                    )
                    old = datum_tensor(datum, "logprobs", device=current.device)
                    advantage = datum_tensor(datum, "advantages", device=current.device)
                    loss = -(torch.exp(current - old) * advantage).sum() / len(datums)
                    loss.backward()
                    loss_sum += float(loss.detach())
                optimizer.step()
                updates += 1
                metrics["trainer/loss_mean"] = loss_sum
            metrics.update(search.stats.metrics())
            if args.save_every > 0 and (step + 1) % args.save_every == 0:
                save_checkpoint(
                    model,
                    tokenizer,
                    optimizer,
                    args.output_dir / f"step-{step + 1}",
                    outer_step=step + 1,
                    optimizer_updates=updates,
                    data_cursor_consumed=(step + 1) * args.questions_per_batch,
                )
            metrics.update(
                {
                    "train/update_skipped": float(skipped),
                    "time/step_seconds": perf_counter() - started,
                }
            )
            logger.log(metrics, step=step)
        save_checkpoint(
            model,
            tokenizer,
            optimizer,
            args.output_dir / "final",
            outer_step=args.max_steps,
            optimizer_updates=updates,
            data_cursor_consumed=args.max_steps * args.questions_per_batch,
        )


if __name__ == "__main__":
    main(parse_args())
