"""Summarize finished runs and paired SC effects on the effective-update axis."""

import json
from pathlib import Path

import numpy as np


def summarize(record):
    validation = record["validation"]
    steps = [r["updates"] for r in validation]
    config = record["config"]
    if steps != list(range(0, config["updates"] + 1, config["eval_every"])):
        raise ValueError("Incomplete validation curve")
    acc = np.asarray([r["accuracy"] for r in validation])
    for r in validation:
        if [a["id"] for a in r["answers"]] != config["validation_ids"]:
            raise ValueError("Validation question IDs changed")
        if r["accuracy"] != np.mean([a["correct"] for a in r["answers"]]):
            raise ValueError("Incorrect validation total")
    sets = {}
    for label in ("original", "fresh"):
        rows = record[label]["answers"]
        expected = record[label]["metrics"]
        sets[label] = {r["id"] for r in rows}
        if len(sets[label]) != expected["eval/count"] or sum(r["correct"] for r in rows) != expected["eval/correct"]:
            raise ValueError("Inconsistent final evaluation")
    if sets["original"] & sets["fresh"]:
        raise ValueError("Fresh test includes original test questions")
    return dict(method=config["method"], interval=config["interval"], seed=config["seed"],
                auc=float(np.trapezoid(acc, steps) / steps[-1]), drawdown=float((np.maximum.accumulate(acc)-acc).max()),
                original=record["original"]["metrics"]["eval/correct"], fresh=record["fresh"]["metrics"]["eval/correct"],
                updates=steps[-1], batches=record["cursor"] // 4, seconds=record["seconds"], url=record["url"])


def main():
    folder = Path(__file__).resolve().parent / "outputs" / "staleness-v2"
    result = {}
    question_sets = {}
    for path in sorted(folder.glob("staleness-v2-*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if not record.get("finished"):
            print(path.stem, "unfinished")
            continue
        for label in ("original", "fresh"):
            ids = tuple(r["id"] for r in record[label]["answers"])
            if ids != question_sets.setdefault(label, ids):
                raise ValueError("Evaluation question schedules differ")
        row = summarize(record)
        result[row["seed"], row["interval"], row["method"]] = row
        print(json.dumps(row))
    for seed, interval, method in sorted(result):
        if method == "tis-sc" and (seed, interval, "tis") in result:
            sc = result[seed, interval, method]
            tis = result[seed, interval, "tis"]
            print("TIS+SC minus TIS", seed, interval, {k: round(sc[k] - tis[k], 5) for k in
                  ("auc", "drawdown", "original", "fresh")})


if __name__ == "__main__":
    main()
