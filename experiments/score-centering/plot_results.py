"""Rebuild the chapter's four figures from saved PyTRIO results, without cloud calls."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

HERE = Path(__file__).resolve().parent
BLUE, SOFT, GRAY = "#4c72b0", "#7fa7d9", "#8c8c8c"
METHODS = {"base": "Base", "naive-is": "IS", "ppo": "PPO", "tis": "CISPO", "sc": "SC", "tis-sc": "CISPO + SC"}
STYLES = {"tis": dict(color="#0072B2", marker="o", linestyle="-"),
          "tis-sc": dict(color="#D55E00", marker="s", linestyle="--", markerfacecolor="white"),
          "sc": dict(color="#00865B", marker="^", linestyle="-.", markerfacecolor="white")}


def configure():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 11, "grid.alpha": .3,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "axes.unicode_minus": False})


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, target):
    fig.savefig(target, dpi=180, bbox_inches="tight", pad_inches=.21, facecolor="white")
    plt.close(fig)


def first_round(source, target):
    counts = []
    for key in METHODS:
        record = read(source / f"gsm8k-{key}-s42.json")
        answers = record["answers"]
        assert len(answers) == 64
        counts.append(sum(row["correct"] for row in answers))
    fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    colors = [GRAY if name == "base" else SOFT if name in ("sc", "tis-sc") else BLUE for name in METHODS]
    bars = ax.bar(list(METHODS.values()), counts, width=.62, color=colors)
    ax.bar_label(bars, labels=[f"{n}/64" for n in counts], padding=3)
    ax.set(ylim=(0, 68), yticks=range(0, 65, 16), ylabel="Correct answers (64 test questions)")
    ax.grid(axis="y")
    save(fig, target / "round1-accuracy.png")


def calibration(stage, target):
    samples = read(stage / "calibration.json")["trainer"]
    lag = sorted(int(k) for k in samples)
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.3), layout="constrained")
    for ax, (key, title, high) in zip(axes, (
        ("kl", "Mean log(q/p) per question", .048), ("ratio_p99", "99th percentile of p/q", 2.05),
        ("clip", "Mean fraction with p/q > 2", .008)), strict=True):
        y = [samples[str(i)][key] for i in lag]
        bars = ax.bar([str(i) for i in lag], y, width=.62, color=BLUE)
        formats = {"kl": ".5f", "ratio_p99": ".2f", "clip": ".2%"}
        ax.bar_label(bars, labels=[format(v, formats[key]) for v in y], fontsize=8, padding=2)
        ax.set(title=title, ylim=(0, high), xlabel="Sampler lag (updates)")
        if key == "clip":
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis="y")
    save(fig, target / "staleness-calibration.png")


def pressure(stage, target):
    interval = read(stage / "calibration.json")["decision"]["interval"]
    if interval is None:
        raise ValueError("Calibration did not select a pressure interval.")
    validation_steps = list(range(0, 65, 4))
    update_steps = list(range(1, 65))
    series = {}
    for method in STYLES:
        path = stage / f"staleness-v2-{method}-i{interval}-s31415.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {METHODS[method]} pressure run: {path}")
        r = read(path)
        if not r.get("finished"):
            raise ValueError(f"Unfinished {METHODS[method]} pressure run: {path}")
        val = r["validation"]
        effective = [b for b in r["history"] if "train/ratio_p99" in b]
        if [v["updates"] for v in val] != validation_steps:
            raise ValueError(f"Incomplete validation curve for {METHODS[method]}: {path}")
        if [b["train/effective_updates"] for b in effective] != update_steps:
            raise ValueError(f"Incomplete training curve for {METHODS[method]}: {path}")
        correct = [sum(a["correct"] for a in v["answers"]) for v in val]
        series[method] = correct, effective

    fig, ax = plt.subplots(figsize=(9.6, 4.2), layout="constrained")
    ratios, (ratio_ax, fraction_ax) = plt.subplots(2, 1, sharex=True, figsize=(9.6, 5.8), layout="constrained")
    for method, style in STYLES.items():
        correct, effective = series[method]
        ax.plot(validation_steps, correct, linewidth=2.2, markersize=6, label=METHODS[method], **style)
        ratio_ax.plot(update_steps, [b["train/ratio_p99"] for b in effective], linewidth=1.5, markersize=3.2,
                      label=METHODS[method], **style)
        fraction_ax.plot(update_steps, [b["train/ratio_above_cap"] for b in effective],
                         linewidth=1.5, markersize=3.2, **style)
    bottom = 2 * int(ax.dataLim.ymin // 2)
    ax.set(yticks=np.arange(bottom,33,2), ylim=(bottom-.4,32.4), ylabel="Correct validation answers (out of 32)")
    ratio_ax.axhline(2, color=GRAY, lw=1.3, ls=":", label="CISPO cap = 2")
    ratio_ax.set(ylabel="99th percentile of token ratio p/q")
    fraction_ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    fraction_ax.set(ylabel="Tokens with p/q > 2", ylim=(0, None))
    for axis in (ax, ratio_ax, fraction_ax):
        axis.set(xticks=range(0,65,8), xlabel="Effective parameter updates")
        axis.grid(axis="y")
    ratio_ax.set_xlabel("")
    for axis in (ax, ratio_ax):
        axis.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=4, frameon=False,
                    borderaxespad=0, handlelength=2.4)
    save(fig, target / "round2-validation.png")
    save(ratios, target / "round2-training-ratios.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=HERE / "outputs")
    parser.add_argument("--images", type=Path, default=HERE / "images")
    args = parser.parse_args()
    configure()
    args.images.mkdir(parents=True, exist_ok=True)
    first_round(args.outputs, args.images)
    calibration(args.outputs / "staleness-v2", args.images)
    pressure(args.outputs / "staleness-v2", args.images)
