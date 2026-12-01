"""绘制 ToolRL 复现的训练曲线与评测对比图。

在仓库根目录运行：

    uv run python experiments/toolrl/analysis.py

输出五张图到 experiments/toolrl/images/：
- training_curves.png    训练过程的 SwanLab 指标曲线
- eval_comparison.png    Base 与各 checkpoint 在 test 集上的格式通过率、完全匹配率等
- eval_behaviors.png     各模型输出中的典型问题计数（多个 <tool_call> 块、编造 <response> 等）
- bfcl_comparison.png    Base 与各 checkpoint 在 BFCL Non-Live 各类别上的准确率（读 bfcl_eval.py 的汇总）
- prefill_ablation.png   预填 <think>（--think-prefill）与默认不预填在 test 和 BFCL 上的对比

评测图直接读取 eval.py 写出的逐条 JSONL，并用同一套奖励规则
（默认归一化 </think> 后的双换行）重新打分，保证不同时间跑的评测口径一致。

训练曲线需要从 SwanLab 拉取。第一次运行时用 --run 指定实验路径
（格式 "用户名/项目/实验ID"，需已 swanlab login 且有权限），数据会缓存到
eval-results/swanlab-curves.json，之后无需联网即可重画。没有缓存也没给路径时跳过该图。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

from reward import RewardConfig, score_response


SCRIPT_DIR = Path(__file__).resolve().parent
RESULT_DIR = SCRIPT_DIR / "eval-results"
IMAGE_DIR = SCRIPT_DIR / "images"
CURVE_CACHE = RESULT_DIR / "swanlab-curves.json"

# (图例名称, eval.py 输出文件名)；文件不存在的条目会被跳过。
EVAL_RUNS = (
    ("Base", "noprefill-base.jsonl"),
    ("Step 10", "noprefill-step10.jsonl"),
    ("Step 20", "noprefill-step20.jsonl"),
)

# (图例名称, bfcl_eval.py 输出的汇总文件名)；文件不存在的条目会被跳过。
BFCL_RUNS = (
    ("Base", "bfcl-noprefill-base.summary.json"),
    ("Step 10", "bfcl-noprefill-step10.summary.json"),
    ("Step 20", "bfcl-noprefill-step20.summary.json"),
)

# (summary 中的类别名, 横轴标签)
BFCL_CATEGORIES = (
    ("simple_python", "simple_python\n(400)"),
    ("multiple", "multiple\n(200)"),
    ("parallel", "parallel\n(200)"),
    ("parallel_multiple", "parallel_multiple\n(200)"),
    ("non_live_ast_average", "Non-Live AST\naverage"),
    ("irrelevance", "irrelevance\n(240)"),
)

# <think> 预填消融：(图例名称, eval.py 输出, bfcl_eval.py 汇总)；任一文件缺失则跳过整张图。
ABLATION_RUNS = (
    ("Base, prefill", "base.jsonl", "bfcl-base.summary.json"),
    ("Base, no prefill", "noprefill-base.jsonl", "bfcl-noprefill-base.summary.json"),
    ("Step 20, prefill", "norm-step20.jsonl", "bfcl-step20.summary.json"),
    ("Step 20, no prefill", "noprefill-step20.jsonl", "bfcl-noprefill-step20.summary.json"),
)
ABLATION_COLORS = ("#8c8c8c", "#cfcfcf", "#4c72b0", "#dd8452")

CURVE_KEYS = (
    ("reward/format_pass_rate", "Format pass rate", True),
    ("reward/exact_match", "Exact match", True),
    ("rollout/gen_len", "Generated tokens", False),
    ("train/degenerate_group_rate", "Degenerate group rate", True),
)

RUN_STYLES = {"norm": ("GRPO", "#4c72b0")}
BAR_COLORS = ("#8c8c8c", "#7fa7d9", "#4c72b0")


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=None, help="训练实验的 SwanLab 路径，如 user/project/run_id")
    parser.add_argument("--strict-think-newline", action="store_true", help="评测图按官方严格格式打分")
    parser.add_argument("--output-dir", type=Path, default=IMAGE_DIR)
    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args()


def configure_style() -> None:
    """统一字体与配色，风格与仓库其他章节的图接近。"""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "savefig.facecolor": "white",
        }
    )


# ---------------------------------------------------------------------------
# 训练曲线
# ---------------------------------------------------------------------------


def fetch_curves(run_paths: dict[str, str]) -> dict[str, dict[str, list[float]]]:
    """从 SwanLab 拉取指定实验的逐步指标。"""
    import swanlab

    api = swanlab.Api()
    curves: dict[str, dict[str, list[float]]] = {}
    for label, path in run_paths.items():
        response = api.run(path).metrics(keys=[key for key, _, _ in CURVE_KEYS])
        curves[label] = {
            series["key"]: [float(point["data"]) for point in sorted(series["metrics"], key=lambda p: p["index"])]
            for series in response["list"]
        }
    return curves


def load_curves(args: argparse.Namespace) -> dict[str, dict[str, list[float]]] | None:
    """优先用命令行给出的 SwanLab 路径刷新缓存；否则读缓存；都没有则返回 None。"""
    run_paths = {label: path for label, path in (("norm", args.run),) if path}
    if run_paths:
        curves = fetch_curves(run_paths)
        if CURVE_CACHE.exists():
            cached = json.loads(CURVE_CACHE.read_text(encoding="utf-8"))
            curves = {**cached, **curves}
        CURVE_CACHE.parent.mkdir(parents=True, exist_ok=True)
        CURVE_CACHE.write_text(json.dumps(curves, indent=2), encoding="utf-8")
        return curves
    if CURVE_CACHE.exists():
        return json.loads(CURVE_CACHE.read_text(encoding="utf-8"))
    return None


def plot_training_curves(curves: dict[str, dict[str, list[float]]], output: Path, dpi: int) -> None:
    """2×2 子图：每个指标一条训练曲线。"""
    figure, axes = plt.subplots(2, 2, figsize=(11, 7))
    for axis, (key, title, is_rate) in zip(axes.flat, CURVE_KEYS, strict=True):
        for label, (legend, color) in RUN_STYLES.items():
            values = curves.get(label, {}).get(key)
            if not values:
                continue
            steps = list(range(1, len(values) + 1))
            axis.plot(steps, values, marker="o", markersize=3.5, linewidth=1.6, color=color, label=legend)
        axis.set_title(title)
        axis.set_xlabel("Training step")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        if is_rate:
            axis.yaxis.set_major_formatter(PercentFormatter(1.0))
            axis.set_ylim(-0.03, 1.03)
    figure.suptitle("ToolRL on Qwen3.5-4B (32 prompts × 4 samples / step)")
    figure.tight_layout()
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


# ---------------------------------------------------------------------------
# 评测对比
# ---------------------------------------------------------------------------


def summarize_eval(path: Path, config: RewardConfig) -> dict[str, float]:
    """用指定奖励规则重新给一次评测的第一条生成打分，并统计输出中的典型问题。"""
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    tool_rows, response_rows = [], []
    format_pass = multi_block = extra_response = 0
    total_tokens = 0
    for row in rows:
        generation = row["generations"][0]
        text = generation["text"]
        result = score_response(text, row["ground_truth"], config)
        format_pass += result.format_reward > 0
        multi_block += text.count("<tool_call>") > 1
        extra_response += "<tool_call>" in text and "<response>" in text
        total_tokens += generation["num_tokens"]
        (tool_rows if row["has_tool_call"] else response_rows).append(result)
    return {
        "format_pass_rate": format_pass / len(rows),
        "exact_match": sum(r.exact_match for r in tool_rows) / max(1, len(tool_rows)),
        "response_format_pass_rate": sum(r.format_reward > 0 for r in response_rows) / max(1, len(response_rows)),
        "multi_block": float(multi_block),
        "extra_response": float(extra_response),
        "avg_gen_tokens": total_tokens / len(rows),
        "num_examples": float(len(rows)),
    }


def load_eval_summaries(config: RewardConfig) -> list[tuple[str, dict[str, float]]]:
    """读取存在的评测文件，返回 (名称, 指标)。"""
    summaries = []
    for name, filename in EVAL_RUNS:
        path = RESULT_DIR / filename
        if path.exists():
            summaries.append((name, summarize_eval(path, config)))
        else:
            print(f"跳过（文件不存在）: {path}")
    return summaries


def grouped_bars(
    axis: Any,
    summaries: list[tuple[str, dict[str, float]]],
    metrics: list[tuple[str, str]],
    percent: bool,
    decimals: int = 0,
    colors: tuple[str, ...] = BAR_COLORS,
) -> None:
    """按指标分组、按模型着色画柱状图，并在柱顶标数值。"""
    width = 0.8 / len(summaries)
    for index, (name, summary) in enumerate(summaries):
        positions = [group + (index - (len(summaries) - 1) / 2) * width for group in range(len(metrics))]
        values = [summary[key] for key, _ in metrics]
        bars = axis.bar(positions, values, width=width, color=colors[index % len(colors)], label=name)
        for bar, value in zip(bars, values, strict=True):
            text = f"{value:.{decimals}%}" if percent else f"{value:.{decimals}f}"
            axis.annotate(
                text,
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    axis.set_xticks(range(len(metrics)), [label for _, label in metrics])
    axis.grid(axis="x", visible=False)


def plot_eval_comparison(summaries: list[tuple[str, dict[str, float]]], output: Path, dpi: int, strict: bool) -> None:
    """评测指标对比：格式通过率、完全匹配率、只需回复样本的格式通过率。"""
    figure, axis = plt.subplots(figsize=(9, 4.8))
    grouped_bars(
        axis,
        summaries,
        [
            ("format_pass_rate", "Format pass rate\n(all 80)"),
            ("exact_match", "Exact match\n(70 tool-call examples)"),
            ("response_format_pass_rate", "Format pass rate\n(10 response-only examples)"),
        ],
        percent=True,
    )
    axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    axis.set_ylim(0, 1.08)
    rule = "strict official format" if strict else "</think> newline normalized"
    axis.set_title(f"ToolRL held-out test set, greedy decoding (scored with {rule})")
    axis.legend(frameon=False, ncol=len(summaries), loc="upper center", bbox_to_anchor=(0.5, -0.18))
    figure.tight_layout()
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def plot_eval_behaviors(summaries: list[tuple[str, dict[str, float]]], output: Path, dpi: int) -> None:
    """输出行为对比：问题计数（左）与平均生成长度（右）。"""
    figure, (count_axis, length_axis) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [2, 1]})
    grouped_bars(
        count_axis,
        summaries,
        [
            ("multi_block", "Multiple <tool_call> blocks"),
            ("extra_response", "<response> after a tool call"),
        ],
        percent=False,
    )
    count_axis.set_ylabel("Outputs (out of 80)")
    count_axis.set_title("Format problems in model outputs")

    names = [name for name, _ in summaries]
    lengths = [summary["avg_gen_tokens"] for _, summary in summaries]
    bars = length_axis.bar(range(len(names)), lengths, color=BAR_COLORS[: len(names)])
    for bar, value in zip(bars, lengths, strict=True):
        length_axis.annotate(
            f"{value:.0f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    length_axis.set_xticks(range(len(names)), names, rotation=20, ha="right")
    length_axis.set_title("Average generated tokens")
    length_axis.grid(axis="x", visible=False)

    count_axis.set_ylim(0, max(max(s["multi_block"], s["extra_response"]) for _, s in summaries) * 1.15 + 1)
    count_axis.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    figure.tight_layout()
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


# ---------------------------------------------------------------------------
# BFCL 评测
# ---------------------------------------------------------------------------


def load_bfcl_summaries() -> list[tuple[str, dict[str, float]]]:
    """读取 bfcl_eval.py 写出的汇总文件，展平成 {类别: 准确率}。"""
    summaries = []
    for name, filename in BFCL_RUNS:
        path = RESULT_DIR / filename
        if not path.exists():
            print(f"跳过（文件不存在）: {path}")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        flat = {category: value["accuracy"] for category, value in data["categories"].items()}
        flat["non_live_ast_average"] = data["non_live_ast_average"]
        summaries.append((name, flat))
    return summaries


def plot_bfcl(summaries: list[tuple[str, dict[str, float]]], output: Path, dpi: int) -> None:
    """BFCL Non-Live 各类别准确率对比；AST 平均分单独用浅色背景标出。"""
    figure, axis = plt.subplots(figsize=(11, 4.8))
    grouped_bars(axis, summaries, list(BFCL_CATEGORIES), percent=True, decimals=1)
    average_index = [key for key, _ in BFCL_CATEGORIES].index("non_live_ast_average")
    axis.axvspan(average_index - 0.5, average_index + 0.5, color="#f0f0f0", zorder=0)
    axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Accuracy")
    axis.set_title("BFCL v4 Non-Live, greedy decoding (AST checker, ToolRL prompt)")
    axis.legend(frameon=False, ncol=len(summaries), loc="upper center", bbox_to_anchor=(0.5, -0.2))
    figure.tight_layout()
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


# ---------------------------------------------------------------------------
# <think> 预填消融
# ---------------------------------------------------------------------------


def load_ablation_summaries(config: RewardConfig) -> list[tuple[str, dict[str, float]]] | None:
    """合并每个模型的 test 指标与 BFCL 指标；任一文件缺失时返回 None。"""
    summaries = []
    for name, eval_file, bfcl_file in ABLATION_RUNS:
        eval_path, bfcl_path = RESULT_DIR / eval_file, RESULT_DIR / bfcl_file
        missing = [str(path) for path in (eval_path, bfcl_path) if not path.exists()]
        if missing:
            print(f"跳过预填消融图（文件不存在）: {', '.join(missing)}")
            return None
        metrics = summarize_eval(eval_path, config)
        bfcl = json.loads(bfcl_path.read_text(encoding="utf-8"))
        metrics["bfcl_ast"] = bfcl["non_live_ast_average"]
        metrics["bfcl_irrelevance"] = bfcl["categories"]["irrelevance"]["accuracy"]
        metrics["bfcl_gen_tokens"] = bfcl["avg_gen_tokens"]
        summaries.append((name, metrics))
    return summaries


def plot_prefill_ablation(summaries: list[tuple[str, dict[str, float]]], output: Path, dpi: int) -> None:
    """预填与不预填 <think> 的对比：准确率类指标（左）与平均生成长度（右）。"""
    figure, (rate_axis, length_axis) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
    grouped_bars(
        rate_axis,
        summaries,
        [
            ("format_pass_rate", "Test\nformat pass rate"),
            ("exact_match", "Test\nexact match"),
            ("bfcl_ast", "BFCL Non-Live\nAST average"),
            ("bfcl_irrelevance", "BFCL\nirrelevance"),
        ],
        percent=True,
        decimals=1,
        colors=ABLATION_COLORS,
    )
    rate_axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    rate_axis.set_ylim(0, 1.08)
    rate_axis.set_title("Accuracy")

    grouped_bars(
        length_axis,
        summaries,
        [("avg_gen_tokens", "Test"), ("bfcl_gen_tokens", "BFCL")],
        percent=False,
        colors=ABLATION_COLORS,
    )
    length_axis.set_title("Average generated tokens")

    handles, labels = rate_axis.get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, ncol=len(summaries), loc="lower center", bbox_to_anchor=(0.5, -0.06))
    figure.suptitle("Ablation: prefilling <think> in the prompt vs. letting the model write it")
    figure.tight_layout()
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    configure_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    curves = load_curves(args)
    if curves:
        path = args.output_dir / "training_curves.png"
        plot_training_curves(curves, path, args.dpi)
        print(f"已保存: {path}")
    else:
        print("跳过训练曲线：没有缓存，也没有给 --run")

    config = RewardConfig(normalize_think_newline=not args.strict_think_newline)
    summaries = load_eval_summaries(config)
    if not summaries:
        print("没有找到任何评测文件，请先运行 eval.py")
        return
    for name, summary in summaries:
        print(
            f"{name:>20}: format={summary['format_pass_rate']:.1%} "
            f"exact={summary['exact_match']:.1%} "
            f"response_format={summary['response_format_pass_rate']:.0%} "
            f"multi_block={summary['multi_block']:.0f} extra_response={summary['extra_response']:.0f} "
            f"tokens={summary['avg_gen_tokens']:.0f}"
        )
    for filename, plot in (
        ("eval_comparison.png", lambda p: plot_eval_comparison(summaries, p, args.dpi, args.strict_think_newline)),
        ("eval_behaviors.png", lambda p: plot_eval_behaviors(summaries, p, args.dpi)),
    ):
        path = args.output_dir / filename
        plot(path)
        print(f"已保存: {path}")

    bfcl_summaries = load_bfcl_summaries()
    if bfcl_summaries:
        path = args.output_dir / "bfcl_comparison.png"
        plot_bfcl(bfcl_summaries, path, args.dpi)
        print(f"已保存: {path}")
    else:
        print("跳过 BFCL 图：没有找到 bfcl_eval.py 的汇总文件")

    ablation_summaries = load_ablation_summaries(config)
    if ablation_summaries:
        path = args.output_dir / "prefill_ablation.png"
        plot_prefill_ablation(ablation_summaries, path, args.dpi)
        print(f"已保存: {path}")


if __name__ == "__main__":
    main()
