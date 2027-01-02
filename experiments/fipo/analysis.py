"""Audit paired GSM8K records, simulate delayed sampling and benchmark Future-KL on CPU."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

import torch
from data import HERE, append_jsonl, load_json
from eval import EVAL_FIELDS, validate_evaluation
from loss import (
    GRPO_BASELINE_CONFIG,
    FIPOConfig,
    compute_discounted_future_kl,
    compute_fipo_policy_loss,
)


def read_result(path):
    record = load_json(path)
    answers = validate_evaluation(record, path)
    cfg = record["config"]
    history = record.get("history", [])
    if not isinstance(history, list) or len(history) != cfg.get("steps", len(history)):
        raise ValueError(f"Incomplete history in {path}")
    for step in history:
        ids = step.get("question_ids") if isinstance(step, dict) else None
        if (
            not isinstance(ids, list)
            or not ids
            or any(type(i) is not int for i in ids)
            or len(ids) != cfg.get("batch_size", len(ids))
        ):
            raise ValueError(f"Missing training question IDs in {path}")
        for key, value in step.items():
            if key.startswith(("fipo/", "ppo/")) and (
                type(value) not in (int, float) or not math.isfinite(value)
            ):
                raise ValueError(f"Invalid {key} in {path}")
    return record, answers


def compare(base_path, result_paths):
    base, reference = read_result(base_path)
    cfg = base["config"]
    label = cfg.get("method", cfg.get("name", "base"))
    print(f"reference ({label}): {base['metrics']['eval/correct']}/{len(reference)}")
    schedule = [s["question_ids"] for s in base.get("history", [])]
    summaries = []
    for path in result_paths:
        record, answers = read_result(path)
        if answers.keys() != reference.keys() or any(
            reference[i]["gold"] != row["gold"] for i, row in answers.items()
        ):
            raise ValueError(f"Different evaluation set in {path}")
        config = record["config"]
        if any(config[key] != cfg[key] for key in EVAL_FIELDS):
            raise ValueError(f"Different evaluation settings in {path}")
        history = record.get("history", [])
        ids = [s["question_ids"] for s in history]
        if ids and schedule and ids != schedule:
            raise ValueError("Training question schedules differ")
        schedule = schedule or ids
        gained = sum(
            not reference[i]["correct"] and r["correct"] for i, r in answers.items()
        )
        lost = sum(
            reference[i]["correct"] and not r["correct"] for i, r in answers.items()
        )
        keys = sorted(
            {k for step in history for k in step if k.startswith(("fipo/", "ppo/"))}
        )
        means = {k: fmean(s[k] for s in history if k in s) for k in keys}
        method = config.get("method", config.get("name", str(path)))
        hits = record["metrics"]["eval/correct"]
        print(
            f"{method}: {hits}/{len(answers)} vs {label}, wrong->right {gained}, right->wrong {lost}"
        )
        if means:
            print("  " + "  ".join(f"{k}={v:.6g}" for k, v in means.items()))
        summaries.append(
            {"method": method, "correct": hits, "gained": gained, "lost": lost, **means}
        )
    return summaries


def _sample(policy, uniforms):
    # Row 0 holds the first decision. Later logits depend on that first bit.
    first = (uniforms[:, 0] < policy[0, 0].sigmoid()).long()
    branch = first + 1
    rest = uniforms[:, 1:] < policy[branch, 1:].sigmoid()
    tokens = torch.cat((first[:, None], rest), dim=1)
    # On branch 1 a strict majority of ones wins. Branch 0 pays nothing.
    reward = (first.bool() & (rest.sum(1) > rest.size(1) / 2)).float()
    return branch, tokens, reward


def _log_probs(policy, branch, tokens):
    logits = torch.cat((policy[0, 0].expand(len(branch), 1), policy[branch, 1:]), dim=1)
    return torch.nn.functional.logsigmoid(logits * (2 * tokens - 1))


def run_cpu_simulation(
    steps=60,
    seed=42,
    sync_every=4,
    length=12,
    groups=16,
    group_size=8,
    learning_rate=48.0,
):
    """Common random draws for both methods, with separate policies and sampler snapshots."""
    if min(steps, sync_every, groups) < 1 or min(length, group_size) < 2:
        raise ValueError("Invalid simulation sizes")
    results = {}
    for method, config in (
        ("grpo", GRPO_BASELINE_CONFIG),
        ("fipo", FIPOConfig(decay_rate=4.0)),
    ):
        generator = torch.Generator().manual_seed(seed)
        policy = torch.zeros(3, length)
        policy[0, 0] = -1.0
        policy.requires_grad_()
        mask = torch.ones(groups * group_size, length, dtype=torch.bool)
        rows = []
        for step in range(steps):
            if step % sync_every == 0:
                sampler = policy.detach().clone()
            branch, tokens, reward = _sample(
                sampler, torch.rand(mask.shape, generator=generator)
            )
            grouped = reward.view(groups, group_size)
            advantage = (
                (grouped - grouped.mean(1, keepdim=True)).reshape(-1, 1).expand_as(mask)
            )
            current = _log_probs(policy, branch, tokens)
            old = _log_probs(sampler, branch, tokens)
            loss, metrics = compute_fipo_policy_loss(
                current, old, advantage, mask, config
            )
            grad, token_grad = torch.autograd.grad(loss, (policy, current))
            with torch.no_grad():
                policy.sub_(learning_rate * grad)
            rows.append(
                {
                    "mean_reward": reward.mean().item(),
                    "early_grad": token_grad[:, 0].abs().mean().item(),
                    "late_grad": token_grad[:, 1:].abs().mean().item(),
                    "influence_mean": metrics["fipo/influence_mean"],
                    "safety_frac": metrics["fipo/safety_frac"],
                    "policy_kl": metrics["ppo/kl"],
                }
            )
        summary = {k: fmean(r[k] for r in rows) for k in rows[0]}
        _, _, final = _sample(
            policy.detach(), torch.rand(4096, length, generator=generator)
        )
        summary["final_reward"] = final.mean().item()
        results[method] = summary
    return results


def _reference(values, mask, decay_rate):
    """Independent FP64 oracle. Large inputs use scalar recurrence to bound memory."""
    values = torch.where(mask, values.double(), 0.0)
    length = values.size(1)
    if length <= 2048:
        idx = torch.arange(length, dtype=torch.float64)
        distance = idx[:, None] - idx[None, :]
        kernel = torch.exp2(-distance.clamp_min(0) / decay_rate).tril()
        result = values @ kernel
    else:
        gamma = 2 ** (-1 / decay_rate)
        rows = values.tolist()
        for row in rows:
            carry = 0.0
            for i in range(length - 1, -1, -1):
                carry = row[i] + gamma * carry
                row[i] = carry
        result = torch.tensor(rows, dtype=torch.float64)
    return torch.where(mask, result, 0.0)


def run_scaling_benchmark(
    lengths=(128, 512, 1024, 2048, 4096, 8192), batch_size=4, chunk_size=128
):
    generator = torch.Generator().manual_seed(42)
    rows = []
    for length in lengths:
        values = torch.randn(batch_size, length, generator=generator) * 0.05
        mask = torch.rand(values.shape, generator=generator) > 0.1
        expected = _reference(values, mask, 32.0)
        actual = compute_discounted_future_kl(values, mask, chunk_size=chunk_size)
        samples = []
        for _ in range(9):
            start = perf_counter()
            compute_discounted_future_kl(values, mask, chunk_size=chunk_size)
            samples.append(1000 * (perf_counter() - start))
        rows.append(
            {
                "length": length,
                "batch_size": batch_size,
                "chunk_size": chunk_size,
                "latency_ms": median(samples),
                "max_abs_error": (actual.double() - expected).abs().max().item(),
                "reference": "dense" if length <= 2048 else "scalar",
            }
        )
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument(
        "--compare",
        nargs="*",
        type=Path,
        metavar="RECORD",
        help="GRPO reference followed by one or more result files",
    )
    parser.add_argument("--output-jsonl", type=Path)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sync-every", type=int, default=4)
    args = parser.parse_args(argv)
    if not args.simulate and not args.benchmark and args.compare is None:
        parser.error("Choose --simulate, --benchmark or --compare")
    torch.set_num_threads(1)

    def report(kind, **metrics):
        row = {"kind": kind, **metrics}
        print(json.dumps(row, allow_nan=False))
        if args.output_jsonl:
            append_jsonl(args.output_jsonl, row)

    if args.simulate:
        for method, metrics in run_cpu_simulation(
            args.steps, args.seed, args.sync_every
        ).items():
            report(
                "simulation",
                method=method,
                steps=args.steps,
                seed=args.seed,
                sync_every=args.sync_every,
                **metrics,
            )
    if args.benchmark:
        for row in run_scaling_benchmark():
            report("benchmark", **row)
    if args.compare is not None:
        paths = args.compare or [
            HERE / "outputs" / f"gsm8k-{m}-s42.json" for m in ("grpo", "fipo")
        ]
        if len(paths) < 2:
            parser.error("--compare needs a reference and at least one result")
        try:
            summaries = compare(paths[0], paths[1:])
        except (OSError, ValueError) as error:
            parser.error(str(error))
        for row in summaries:
            if args.output_jsonl:
                append_jsonl(args.output_jsonl, {"kind": "comparison", **row})


if __name__ == "__main__":
    main()
