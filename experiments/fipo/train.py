"""Train GSM8K GRPO or FIPO with a periodically refreshed PyTRIO sampler."""

import argparse
import math
from dataclasses import replace
from time import monotonic

import torch
from data import HERE, MODEL, PROJECT, append_jsonl, examples, save_json
from eval import evaluate_checkpoint
from loss import FIPO_DEFAULT_CONFIG, GRPO_BASELINE_CONFIG, compute_fipo_policy_loss
from rollout import named_client, rollout
from torch.nn.utils.rnn import pad_sequence


def make_fipo_loss_fn(samples, config):
    """Strip prompt targets, then pad only the responses for the local PyTRIO callback."""
    if not samples:
        raise ValueError("Empty sample batch")

    def loss_fn(_, logprobs):
        current, old, advantages = [], [], []
        for sample, values in zip(samples, logprobs, strict=True):
            offset = len(sample.prompt) - 1
            length = len(sample.tokens)
            if (
                offset < 0
                or not length
                or len(sample.logq) != length
                or values.numel() != offset + length
            ):
                raise ValueError("Misaligned prompt, response or logprobs")
            row = values.reshape(-1)[offset:]
            current.append(row)
            dtype = torch.promote_types(row.dtype, torch.float32)
            old.append(row.new_tensor(sample.logq, dtype=dtype))
            advantages.append(row.new_full((length,), sample.advantage, dtype=dtype))
        logp = pad_sequence(current, batch_first=True)
        lengths = torch.tensor([row.numel() for row in current], device=logp.device)
        mask = torch.arange(logp.size(1), device=logp.device) < lengths[:, None]
        loss, metrics = compute_fipo_policy_loss(
            logp,
            pad_sequence(old, batch_first=True),
            pad_sequence(advantages, batch_first=True),
            mask,
            config,
        )
        if not all(math.isfinite(x) for x in metrics.values()):
            raise FloatingPointError("Non-finite policy loss or diagnostic")
        return loss, metrics

    return loss_fn


def build_config(args):
    if args.method == "grpo":
        return GRPO_BASELINE_CONFIG
    overrides = {
        k: vars(args)[k] for k in FIPO_DEFAULT_CONFIG.to_dict() if k in vars(args)
    }
    return replace(FIPO_DEFAULT_CONFIG, **overrides)


def optional_float(value):
    return None if value.lower() == "none" else float(value)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("grpo", "fipo"), required=True)
    parser.add_argument("--name")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--sync-every", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-count", type=int, default=64)
    parser.add_argument(
        "--swanlab-mode",
        default="cloud",
        choices=("cloud", "online", "offline", "local", "disabled"),
    )
    group = parser.add_argument_group(
        "FIPO overrides (use none to disable optional bounds)"
    )
    group.add_argument(
        "--kl-mode", choices=("k1", "k2", "k3"), default=argparse.SUPPRESS
    )
    group.add_argument("--chunk-size", type=int, default=argparse.SUPPRESS)
    group.add_argument(
        "--dual-clip-participation-mask",
        action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS,
    )
    for flag in (
        "decay-rate",
        "alpha",
        "safety-min-weight",
        "max-future-kl",
        "eps-clip-low",
        "eps-clip-high",
    ):
        group.add_argument("--" + flag, type=float, default=argparse.SUPPRESS)
    for flag in ("gamma", "clip-low", "clip-high", "safety-threshold", "dual-clip"):
        group.add_argument("--" + flag, type=optional_float, default=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if (
        min(
            args.steps,
            args.batch_size,
            args.sync_every,
            args.max_tokens,
            args.eval_count,
        )
        <= 0
        or args.group_size < 2
        or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
    ):
        parser.error(
            "Positive sizes and learning rate and a group size of at least two are required"
        )
    if (
        args.method == "grpo"
        and vars(args).keys() & FIPO_DEFAULT_CONFIG.to_dict().keys()
    ):
        parser.error(
            "GRPO uses a fixed baseline. Use --method fipo --alpha 0 for PPO ablations."
        )
    try:
        build_config(args)
    except ValueError as error:
        parser.error(str(error))
    return args


def train(args):
    import pytrio as trio
    import swanlab

    name = args.name or f"gsm8k-{args.method}-s{args.seed}"
    path = HERE / "outputs" / f"{name}.json"
    trace = path.with_suffix(".jsonl")
    if path.exists() or trace.exists():
        raise FileExistsError(f"Existing experiment {name}. Choose a new --name.")
    policy = build_config(args)
    config = {
        **vars(args),
        **policy.to_dict(),
        "name": name,
        "model": MODEL,
        "lora_rank": 32,
        "temperature": 1,
        "top_p": 1,
        "eval_seed": 42,
        "eval_temperature": 0,
        "eval_split": "test",
    }
    rows = examples("train", args.steps * args.batch_size, args.seed)
    service = named_client(
        trio.ServiceClient,
        display_name=PROJECT,
        description="GSM8K policy optimization with controlled sampler lag.",
    )
    trainer = named_client(
        service.create_lora_training_client,
        base_model=MODEL,
        rank=32,
        seed=args.seed,
        display_name=f"{PROJECT}-{name}",
        description=f"GSM8K {args.method.upper()} LoRA training.",
    )
    run = swanlab.init(
        project=PROJECT,
        experiment_name=name,
        mode=args.swanlab_mode,
        config=config,
        logdir=str(HERE / "swanlog"),
    )
    try:
        tokenizer = trainer.get_tokenizer()
        adam = trio.AdamParams(learning_rate=args.learning_rate, beta1=0.9, beta2=0.95)
        history = []
        updates = 0
        started = monotonic()
        for step in range(args.steps):
            if step % args.sync_every == 0:
                sampler = trainer.save_weights_and_get_sampling_client()
                snapshot = updates
            batch = rows[step * args.batch_size : (step + 1) * args.batch_size]
            samples, metrics = rollout(
                sampler, tokenizer, batch, args.group_size, args.max_tokens, args.seed
            )
            metrics["train/sampler_lag"] = updates - snapshot
            if samples:
                datums = [
                    trio.Datum(
                        model_input=trio.ModelInput.from_ints(s.prompt + s.tokens[:-1]),
                        loss_fn_inputs={
                            "target_tokens": [0] * (len(s.prompt) - 1) + s.tokens
                        },
                    )
                    for s in samples
                ]
                loss_fn = make_fipo_loss_fn(samples, policy)
                result = trainer.forward_backward_custom(datums, loss_fn).result()
                metrics.update(
                    {
                        k: float(v)
                        for k, v in result.metrics.items()
                        if k.startswith(("ppo/", "fipo/"))
                    }
                )
                trainer.optim_step(adam).result()
                updates += 1
            metrics["train/updates"] = updates
            metrics["train/seconds"] = monotonic() - started
            history.append(
                {"step": step + 1, "question_ids": [r.idx for r in batch], **metrics}
            )
            append_jsonl(trace, history[-1])
            swanlab.log(metrics, step=step + 1)
            print(f"{name} step {step + 1}/{args.steps}: {metrics}", flush=True)
        weights = trainer.save_weights_for_sampler(name=name).result().path
        save_json(
            path,
            {
                "config": config,
                "checkpoint": weights,
                "history": history,
                "url": getattr(run, "url", None),
            },
        )
        del sampler, trainer, service
        metrics = evaluate_checkpoint(path, tokenizer)
        swanlab.log(metrics, step=args.steps + 1)
    finally:
        run.finish()


if __name__ == "__main__":
    train(parse_args())
