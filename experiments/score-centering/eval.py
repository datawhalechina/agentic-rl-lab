"""Evaluate base or a sampler checkpoint on a deterministic GSM8K test subset."""

import argparse
import json
from pathlib import Path
from time import monotonic

import pytrio as trio
import swanlab

from data import HERE, MODEL, PROJECT, build_prompt, examples, get_stop_sequences, save_json
from reward import judge


def evaluate(sampler, tokenizer, count, seed, max_tokens):
    return evaluate_rows(sampler, tokenizer, examples("test", count, seed), seed, max_tokens)


def evaluate_rows(sampler, tokenizer, rows, seed, max_tokens):
    count = len(rows)
    answers = []
    stop = get_stop_sequences(tokenizer)
    for start in range(0, len(rows), 8):
        batch = rows[start:start + 8]
        futures = [
            sampler.sample(
                prompt=trio.ModelInput.from_ints(build_prompt(tokenizer, question)),
                num_samples=1, return_text=True,
                sampling_params=trio.SamplingParams(max_tokens=max_tokens, temperature=0,
                                                    stop=stop, seed=seed + idx),
            )
            for idx, question, _ in batch
        ]
        for (idx, _, gold), future in zip(batch, futures, strict=True):
            seq = future.result().sequences[0]
            text = seq.text if seq.text is not None else tokenizer.decode(seq.tokens)
            prediction, correct = judge(text, gold)
            answers.append(dict(id=idx, gold=gold, prediction=prediction,
                                correct=correct, tokens=len(seq.tokens)))
    correct = sum(a["correct"] for a in answers)
    return {"eval/count": count, "eval/correct": correct, "eval/accuracy": correct / count,
            "eval/format_rate": sum(a["prediction"] is not None for a in answers) / count}, answers


def evaluate_checkpoint(path, run=None, tokenizer=None):
    record = json.loads(path.read_text(encoding="utf-8"))
    config = record["config"]
    if run is None:
        run = swanlab.init(project=PROJECT, id=record["url"].rstrip("/").split("/")[-1],
                           resume="must", mode="cloud", logdir=str(HERE / "swanlog"))
    if "answers" not in record:
        sampler = trio.ServiceClient(
            display_name=f"{PROJECT}-eval-backfill",
            description="Score Centering GSM8K evaluation backfill session for saved checkpoints.",
        ).create_sampling_client(base_model=config["model"],
                                 model_path=record["checkpoint"])
        if tokenizer is None:
            tokenizer = sampler.get_tokenizer()
        start = monotonic()
        metrics, answers = evaluate(sampler, tokenizer, config["eval_count"],
                                    config["eval_seed"], config["max_tokens"])
        metrics["eval/seconds"] = monotonic() - start
        record.update(metrics=metrics, answers=answers)
        save_json(path, record)
    swanlab.log(record["metrics"], step=config["steps"] + 1)
    print(record["metrics"], flush=True)
    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--weights")
    source.add_argument("--record", type=Path, help="Finish evaluation using a saved training record")
    parser.add_argument("--name", default="base")
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.record:
        evaluate_checkpoint(args.record)
        raise SystemExit(0)
    config = dict(model=MODEL, checkpoint=args.weights, seed=args.seed, max_tokens=args.max_tokens,
                  eval_count=args.count, temperature=0, split="test")
    sampler = trio.ServiceClient(
        display_name=f"{PROJECT}-eval",
        description="Score Centering GSM8K deterministic test subset evaluation session.",
    ).create_sampling_client(base_model=MODEL, model_path=args.weights)
    run = swanlab.init(project=PROJECT, experiment_name=args.name, config=config, mode="cloud",
                       logdir=str(HERE / "swanlog"))
    start = monotonic()
    metrics, records = evaluate(sampler, sampler.get_tokenizer(), args.count, args.seed, args.max_tokens)
    metrics["eval/seconds"] = monotonic() - start
    swanlab.log(metrics)
    save_json(args.output or HERE / "outputs" / f"{args.name}.json",
              dict(config=config, metrics=metrics, answers=records, url=run.url))
    print(metrics, flush=True)
    run.finish()
