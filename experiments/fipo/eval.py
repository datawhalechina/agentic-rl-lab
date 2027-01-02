"""Greedy evaluation of a base model or PyTRIO checkpoint on a fixed GSM8K subset."""

import argparse
import math
from pathlib import Path
from time import monotonic

from data import (
    HERE,
    MODEL,
    PROJECT,
    build_prompt,
    examples,
    get_stop_sequences,
    load_json,
    save_json,
)
from reward import canonical_answer, judge
from rollout import named_client

EVAL_FIELDS = (
    "model",
    "max_tokens",
    "eval_seed",
    "eval_count",
    "eval_temperature",
    "eval_split",
)


def _config(record, path):
    cfg = record.get("config") if isinstance(record, dict) else None
    if not isinstance(cfg, dict) or not cfg:
        raise ValueError(f"Missing evaluation config in {path}")
    for key in EVAL_FIELDS:
        if cfg.get(key) is None:
            raise ValueError(f"Missing {key} in {path}")
    if any(
        type(cfg[k]) is not int or cfg[k] <= 0 for k in ("eval_count", "max_tokens")
    ):
        raise ValueError(f"Invalid evaluation sizes in {path}")
    return cfg


def _metrics(answers):
    count = len(answers)
    hits = sum(row["correct"] for row in answers)
    return {
        "eval/count": count,
        "eval/correct": hits,
        "eval/accuracy": hits / count,
        "eval/format_rate": sum(row["prediction"] is not None for row in answers)
        / count,
    }


def validate_evaluation(record, path):
    """Audit cached grades and totals without creating a sampling client."""
    cfg = _config(record, path)
    rows, metrics = record.get("answers"), record.get("metrics")
    if not isinstance(rows, list) or len(rows) != cfg["eval_count"]:
        raise ValueError(f"Missing or incomplete answers in {path}")
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError(f"Missing metrics in {path}")
    answers = {}
    for row in rows:
        if (
            not isinstance(row, dict)
            or not {"id", "gold", "prediction", "correct"} <= row.keys()
        ):
            raise ValueError(f"Incomplete answer in {path}")
        idx, pred = row["id"], row["prediction"]
        if type(idx) is not int or idx in answers:
            raise ValueError(f"Invalid or duplicate evaluation ID in {path}")
        if not isinstance(row["gold"], str) or not canonical_answer(row["gold"]):
            raise ValueError(f"Invalid gold answer on item {idx} in {path}")
        if pred is not None and (not isinstance(pred, str) or not pred.strip()):
            raise ValueError(f"Invalid prediction on item {idx} in {path}")
        correct = pred is not None and canonical_answer(pred) == canonical_answer(
            row["gold"]
        )
        if row["correct"] != int(correct):
            raise ValueError(f"Grade mismatch on item {idx} in {path}")
        answers[idx] = row
    for key, expected in _metrics(rows).items():
        value = metrics.get(key)
        if type(value) not in (int, float) or not math.isclose(value, expected):
            raise ValueError(f"Missing or incorrect {key} in {path}")
    return answers


def evaluate(sampler, tokenizer, count, seed, max_tokens):
    if min(count, max_tokens) <= 0:
        raise ValueError("count and max_tokens must be positive")
    import pytrio as trio

    rows = examples("test", count, seed)
    answers = []
    stop = get_stop_sequences(tokenizer)
    for start in range(0, count, 8):
        batch = rows[start : start + 8]
        futures = [
            sampler.sample(
                prompt=trio.ModelInput.from_ints(build_prompt(tokenizer, row.question)),
                num_samples=1,
                return_text=True,
                sampling_params=trio.SamplingParams(
                    max_tokens=max_tokens, temperature=0, stop=stop, seed=seed + row.idx
                ),
            )
            for row in batch
        ]
        for row, future in zip(batch, futures, strict=True):
            (seq,) = future.result().sequences
            prediction, correct = judge(
                seq.text if seq.text is not None else tokenizer.decode(seq.tokens),
                row.answer,
            )
            answers.append(
                {
                    "id": row.idx,
                    "gold": row.answer,
                    "prediction": prediction,
                    "correct": correct,
                    "tokens": len(seq.tokens),
                }
            )
    if len(answers) != count:
        raise ValueError("Incomplete evaluation batch")
    return _metrics(answers), answers


def evaluate_checkpoint(path, tokenizer=None):
    record = load_json(path)
    if isinstance(record, dict) and "answers" in record:
        validate_evaluation(record, path)
        return record["metrics"]
    config = _config(record, path)
    if "checkpoint" not in record or not config.get("name"):
        raise ValueError(f"Missing checkpoint or experiment name in {path}")
    if config["eval_temperature"] != 0 or config["eval_split"] != "test":
        raise ValueError("Only greedy evaluation on the test split is supported")
    import pytrio as trio

    service = named_client(
        trio.ServiceClient,
        display_name=f"{PROJECT}-eval",
        description="Deterministic GSM8K test evaluation.",
    )
    sampler = named_client(
        service.create_sampling_client,
        base_model=config["model"],
        model_path=record["checkpoint"],
        display_name=config["name"],
        description="Greedy GSM8K decoding for paired comparison.",
    )
    started = monotonic()
    metrics, answers = evaluate(
        sampler,
        tokenizer or sampler.get_tokenizer(),
        config["eval_count"],
        config["eval_seed"],
        config["max_tokens"],
    )
    metrics["eval/seconds"] = monotonic() - started
    record.update(metrics=metrics, answers=answers)
    save_json(path, record)
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--weights")
    source.add_argument(
        "--record", type=Path, help="Complete a saved record using its own settings"
    )
    parser.add_argument("--name", default="base")
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--swanlab-mode", default="cloud")
    args = parser.parse_args(argv)
    if args.record:
        print(evaluate_checkpoint(args.record))
        return
    if min(args.count, args.max_tokens) <= 0:
        parser.error("count and max-tokens must be positive")
    import swanlab

    path = args.output or HERE / "outputs" / f"{args.name}.json"
    if path.exists():
        raise FileExistsError(f"Choose a new output path: {path}")
    config = {
        "name": args.name,
        "model": MODEL,
        "eval_seed": args.seed,
        "max_tokens": args.max_tokens,
        "eval_count": args.count,
        "eval_temperature": 0,
        "eval_split": "test",
    }
    run = swanlab.init(
        project=PROJECT,
        experiment_name=args.name,
        config=config,
        mode=args.swanlab_mode,
        logdir=str(HERE / "swanlog"),
    )
    try:
        save_json(
            path,
            {
                "config": config,
                "checkpoint": args.weights,
                "url": getattr(run, "url", None),
            },
        )
        metrics = evaluate_checkpoint(path)
        swanlab.log(metrics)
        print(metrics, flush=True)
    finally:
        run.finish()


if __name__ == "__main__":
    main()
