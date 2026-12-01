"""使用 PyTorch 在 text-only ALFWorld 上训练逐步决策策略。

先下载环境数据，再从仓库根目录启动一次最小训练：

uv run --project local alfworld-download \
    --data-dir "$PWD/experiments/alfworld/datasets/alfworld"

测试：

uv run --project local python experiments/alfworld/local/train_torch.py \
    --max-steps 10 \
    --games-per-batch 4 \
    --group-size 8 \
    --save-every 5 \
    --loss-reduction sum \
    --swanlab-mode disabled \
    --output-dir outputs/alfworld-torch-trial

正式训练：

uv run --project local python experiments/alfworld/local/train_torch.py \
    --max-steps 80 --games-per-batch 8 --group-size 8 \
    --save-every 20 --loss-reduction sum \
    --swanlab-mode online \
    --output-dir outputs/alfworld-torch
"""

import json
from pathlib import Path
import sys
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from local.sampling import make_torch_sampler
from local.tool_training import ToolTextFallback
from local.torch_runtime import (
    adapter_revision,
    aligned_token_logprobs,
    attach_lora,
    load_adapter,
    load_base_model,
    parse_chapter_args,
    prepare_output,
    save_checkpoint,
)
from local.tracking import TrainingLogger
from experiments.alfworld.local.task import collect, prepare


def parse_args(argv=None):
    """解析章节 PPO 配置和本地损失归约参数。"""
    return parse_chapter_args("alfworld", argv=argv)


def restore_adapter_settings(args, adapter):
    """从 adapter 目录读取配置并原地更新 args，返回 None。

    沿用记录的基座、revision 和 LoRA 配置，显式 revision 优先。
    本函数只读取配置，adapter 权重由 load_policy 随后加载。
    不读取 training_state.pt。
    优化器重新创建，训练步数、更新计数和数据游标均从零开始。
    """
    requested = args.revision
    explicit = getattr(args, "revision_explicit", True)
    args.revision = adapter_revision(adapter, requested if explicit else None) or requested
    config_path = Path(adapter) / "adapter_config.json"
    if not config_path.is_file():
        return
    config = json.loads(config_path.read_text(encoding="utf-8"))
    args.base_model = config.get("base_model_name_or_path") or args.base_model
    if config.get("r") is not None:
        args.lora_rank = config["r"]
    if config.get("lora_alpha") is not None:
        args.lora_alpha = config["lora_alpha"]
    if config.get("target_modules") is not None:
        args.lora_target_modules = config["target_modules"]


def load_policy(args):
    """按指定精度加载基座与 LoRA adapter，返回模型和 tokenizer。"""
    torch.manual_seed(args.seed)
    adapter = args.adapter_path
    if adapter is not None:
        restore_adapter_settings(args, adapter)
    model, tokenizer = load_base_model(
        args.base_model, args.revision, args.device, args.dtype
    )
    # 实际加载的 commit 写回参数，运行记录与后续步骤共用同一版本。
    args.revision = getattr(model.config, "_commit_hash", None) or args.revision
    if adapter:
        model = load_adapter(model, str(adapter), is_trainable=True)
    else:
        targets = args.lora_target_modules
        if not getattr(args, "train_unembed", True):
            targets = ",".join(name for name in targets.split(",") if name != "lm_head")
        model, _ = attach_lora(
            model,
            args.lora_rank,
            args.lora_alpha or args.lora_rank,
            targets,
            strict=False,
        )
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    if args.gradient_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    else:
        # attach_lora 默认开启重算；显式关闭也要作用于新建的 adapter。
        model.gradient_checkpointing_disable()
    return model, tokenizer


def datum_fields(item):
    """把 Datum 的 ``loss_fn_inputs`` 转成 Python 列表或标量。"""
    datum = getattr(item, "datum", item)
    fields = {}
    for key, value in datum.loss_fn_inputs.items():
        fields[key] = (
            value.tolist() if hasattr(value, "tolist") else getattr(value, "data", value)
        )
    return fields


def training_mask(fields):
    """返回训练位置掩码，按 loss_mask、completion_mask、action_mask 的顺序查找。

    没有显式掩码时，使用非零 weights。若也没有 weights，则将旧对数概率
    或优势任一非零的位置计入掩码。
    """
    for key in ("loss_mask", "completion_mask", "action_mask"):
        if key in fields:
            return [bool(value) for value in fields[key]]
    if "weights" in fields:
        return [value != 0 for value in fields["weights"]]
    return [
        old != 0 or advantage != 0
        for old, advantage in zip(fields["logprobs"], fields["advantages"], strict=True)
    ]


def loss_denominator(datums, reduction):
    """返回损失分母：``sum`` 为 1，``token_mean`` 为参与训练的 token 数。"""
    if reduction == "sum":
        return 1.0
    if reduction != "token_mean":
        raise ValueError(f"未知 loss reduction: {reduction}")
    count = sum(sum(training_mask(datum_fields(item))) for item in datums)
    if count == 0:
        raise ValueError("没有参与训练的 token")
    return float(count)


def score_datum(model, item, *, chunk_size=64):
    """返回纯文本 Datum 在当前策略下的 logprob、旧 logprob 与优势，只取训练位。"""
    datum = getattr(item, "datum", item)
    fields = datum_fields(datum)
    chunks = datum.model_input.chunks
    if not all(hasattr(chunk, "tokens") for chunk in chunks):
        raise ValueError("本章只用纯文本 Datum；多模态输入不在范围内")
    inputs = [token for chunk in chunks for token in chunk.tokens]
    selected = [index for index, active in enumerate(training_mask(fields)) if active]
    current = aligned_token_logprobs(
        model,
        inputs,
        fields["target_tokens"],
        positions=selected,
        chunk_size=chunk_size,
    )
    old = torch.tensor(fields["logprobs"], dtype=torch.float32, device=current.device)[
        selected
    ]
    advantages = torch.tensor(
        fields["advantages"], dtype=torch.float32, device=current.device
    )[selected]
    return current, old, advantages


def main(args):
    """采集文本游戏轨迹，只在有有效 Datum 时更新策略，并保存 checkpoint。"""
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
    games, config = prepare(args)
    updates = 0
    with TrainingLogger(
        args, prepare_output(args, tracking_tags=["alfworld", "grpo"])
    ) as logger:
        for step in range(args.max_steps):
            started = perf_counter()
            sampler.task_id = f"local-step-{step}"
            datums, metrics = collect(args, sampler, tokenizer, games, config, step)
            if datums:
                denominator = loss_denominator(datums, args.loss_reduction)
                optimizer.zero_grad(set_to_none=True)
                total_loss = 0.0
                # 每条完整轨迹为一个物理 microbatch；整轮统一更新一次。
                for datum in datums:
                    current, old, advantages = score_datum(
                        model,
                        datum,
                        chunk_size=args.logprob_chunk_size,
                    )
                    ratio = (current - old).exp()
                    clipped = ratio.clamp(args.ppo_clip_low, args.ppo_clip_high)
                    loss = (
                        -(ratio * advantages).minimum(clipped * advantages).sum()
                        / denominator
                    )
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
            if args.save_every > 0 and (step + 1) % args.save_every == 0:
                save_checkpoint(
                    model,
                    tokenizer,
                    optimizer,
                    args.output_dir / f"step-{step + 1}",
                    outer_step=step + 1,
                    optimizer_updates=updates,
                    data_cursor_consumed=(step + 1) * args.games_per_batch,
                )
            metrics["time/update_seconds"] = perf_counter() - started
            logger.log(metrics, step=step)
        save_checkpoint(
            model,
            tokenizer,
            optimizer,
            args.output_dir / "final",
            outer_step=args.max_steps,
            optimizer_updates=updates,
            data_cursor_consumed=args.max_steps * args.games_per_batch,
        )


if __name__ == "__main__":
    main(parse_args())
