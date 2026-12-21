"""Recompute scores and paired flips from the saved per-question records."""

import argparse
import json
from pathlib import Path


def read_result(path):
    result = json.loads(path.read_text(encoding="utf-8"))
    answers = {row["id"]: row for row in result["answers"]}
    if len(answers) != len(result["answers"]) or len(answers) != result["metrics"]["eval/count"]:
        raise ValueError(f"Missing or duplicate evaluation IDs in {path}")
    for row in answers.values():
        prediction = row["prediction"]
        normalized = prediction.replace(",", "").strip().rstrip(".") if prediction else None
        if row["correct"] != int(normalized == row["gold"]):
            raise ValueError(f"Grade mismatch on item {row['id']} in {path}")
    if sum(row["correct"] for row in answers.values()) != result["metrics"]["eval/correct"]:
        raise ValueError(f"Incorrect evaluation total in {path}")
    return result, answers


def compare(base_path, paths):
    base, reference = read_result(base_path)
    baseline = sum(row["correct"] for row in reference.values())
    config = base["config"]
    reference_label = config.get("method", "base")
    eval_seed = config.get("eval_seed", config["seed"])
    temperature = config.get("eval_temperature", config["temperature"])
    print(f"reference ({reference_label}): {baseline}/{len(reference)}  {base['url']}")
    if "history" in base:
        paths = [base_path, *(path for path in paths if path != base_path)]
    schedules = []
    for path in paths:
        result, answers = read_result(path)
        if answers.keys() != reference.keys() or any(
            r["gold"] != answers[i]["gold"] for i, r in reference.items()
        ):
            raise ValueError(f"Different evaluation set in {path}")
        config = result["config"]
        if (config["model"], config["max_tokens"], config["eval_seed"], config["eval_temperature"]) != (
            base["config"]["model"], base["config"]["max_tokens"], eval_seed, temperature,
        ):
            raise ValueError(f"Different evaluation settings in {path}")
        hist = result["history"]
        if len(hist) != config["steps"]:
            raise ValueError(f"Incomplete history in {path}")
        schedules.append([row["question_ids"] for row in hist])
        gained = sum(not reference[i]["correct"] and row["correct"] for i, row in answers.items())
        lost = sum(reference[i]["correct"] and not row["correct"] for i, row in answers.items())
        hits = baseline + gained - lost
        print(f"{config['method']}: {hits}/{len(answers)} ({hits/len(answers):.2%}), "
              f"vs {reference_label}: wrong->right {gained}, right->wrong {lost}, "
              f"updates {hist[-1]['train/updates']}/{len(hist)}, "
              f"train {hist[-1]['train/seconds']:.0f}s, eval {result['metrics']['eval/seconds']:.0f}s, "
              f"{result['url']}")
    if any(schedule != schedules[0] for schedule in schedules):
        raise ValueError("Training question schedules differ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default_dir = Path(__file__).resolve().parent / "outputs"
    parser.add_argument("--reference", "--base", dest="base", type=Path, default=default_dir / "gsm8k-base-s42.json",
                        help="Base evaluation or a training record to use for paired comparisons")
    parser.add_argument("results", nargs="*", type=Path)
    args = parser.parse_args()
    paths = args.results or [default_dir / f"gsm8k-{method}-s42.json"
                             for method in ("naive-is", "ppo", "tis", "sc", "tis-sc")]
    compare(args.base, paths)
