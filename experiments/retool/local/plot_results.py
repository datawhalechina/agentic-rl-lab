import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from local.model_identity import check_base_identity


def load_result(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """读取一次完整评测，返回唯一末行汇总及逐题记录。"""
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    if not records or records[-1].get("type") != "summary":
        raise ValueError(f"{path}: 缺少末行 summary")
    if sum(item.get("type") == "summary" for item in records) != 1:
        raise ValueError(f"{path}: 不能合并多次评测")
    return records[-1], records[:-1]


def check_identity(base: dict[str, Any], trained: dict[str, Any]) -> None:
    """从两份汇总核对基座、版本和评测配置，不推断训练后端或步数。"""
    required = ("base_model", "requested_base_model", "resolved_revision",
                "model_path", "evaluation_config")
    if any(key not in item for item in (base, trained) for key in required):
        raise ValueError("结果缺少模型身份或评测配置，请用当前入口重新评测")
    model = base["base_model"]
    if not isinstance(model, str) or not model:
        raise ValueError("基座模型不一致")
    if base["model_path"] is not None or not trained["model_path"]:
        raise ValueError("需要一份基座结果和一份 checkpoint 结果")
    check_base_identity(base, trained)
    config = base["evaluation_config"]
    if not isinstance(config, dict) or not config or config != trained["evaluation_config"]:
        raise ValueError("评测配置缺失或不一致，请用当前入口重新评测")


def check_metric(value: Any, expected: float) -> float:
    """验证汇总比例有限且与逐题重算结果一致，返回浮点比例。"""
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError("指标必须为数值")
    if not math.isfinite(value) or not 0 <= value <= 1 or not math.isclose(value, expected, abs_tol=1e-9):
        raise ValueError(f"指标与逐题数据不一致: {value} != {expected}")
    return float(value)


def parse_args() -> argparse.Namespace:
    """解析基座结果、checkpoint 结果和图片输出三个路径。"""
    parser = argparse.ArgumentParser(description="从本次本地评测 JSONL 绘制 Base 与 checkpoint 对比")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def metrics(summary: dict[str, Any], rows: list[dict[str, Any]]) -> tuple[dict[int, Any], list[float]]:
    """核对全部 30 道 AIME25 及采样条数，重算 Average@N、Pass@N 和格式率。"""
    n = summary["val_n"]
    if type(n) is not int or n < 1 or summary["dataset"] != "yentinglin/aime_2025" or summary["mode"] != "retool":
        raise ValueError("需要 ReTool 模式的 AIME25 结果及正整数 val_n")
    identities = {}
    correct = passed = formatted = 0
    for row in rows:
        if row["type"] != "problem" or row["problem_id"] in identities:
            raise ValueError("题目类型错误或题目重复")
        identities[row["problem_id"]] = (row["problem"], row["ground_truth"])
        generations = row["generations"]
        if len(generations) != n or row["val_n"] != n:
            raise ValueError("每题采样数不一致")
        if any(type(item["correct"]) is not bool or type(item["formatted"]) is not bool for item in generations):
            raise ValueError("正确性和格式标记必须为布尔值")
        hits = sum(item["correct"] for item in generations)
        if row["num_correct"] != hits or row["pass_at_n"] != bool(hits):
            raise ValueError("逐题汇总与生成记录不一致")
        correct += hits
        passed += bool(hits)
        formatted += sum(item["formatted"] for item in generations)
    if len(rows) != 30 or summary["problems"] != 30 or summary["generations"] != 30 * n:
        raise ValueError("需要完整 30 题评测")
    expected = (correct / (30 * n), passed / 30, formatted / (30 * n))
    keys = ("average_at_n", "pass_at_n", "format_rate")
    return identities, [check_metric(summary[key], value) for key, value in zip(keys, expected, strict=True)]


def main(args: argparse.Namespace) -> None:
    """核对模型、数据和采样身份后，绘制准确率及格式率双面板图。"""
    base, base_rows = load_result(args.base)
    trained, trained_rows = load_result(args.checkpoint)
    check_identity(base, trained)
    if base["val_n"] != trained["val_n"]:
        raise ValueError("两次评测的 val_n 不一致")
    base_ids, before = metrics(base, base_rows)
    trained_ids, after = metrics(trained, trained_rows)
    if base_ids != trained_ids:
        raise ValueError("两次评测的题目或答案不一致")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    n = base["val_n"]
    for index, label in enumerate((f"Average@{n}", f"Pass@{n}")):
        axes[0].bar([index * 0.35, 1 + index * 0.35], [before[index], after[index]], width=0.35, label=label)
    axes[0].set_xticks([0.175, 1.175], ["Base", "Checkpoint"])
    axes[0].legend()
    axes[0].set_title(f"Average@{n} & Pass@{n}")
    axes[1].plot(["Base", "Checkpoint"], [before[2], after[2]], marker="s")
    axes[1].set_title("Valid Answer Format Rate")
    for axis in axes:
        axis.set_ylim(0, 1)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    figure.suptitle("ReTool Checkpoint Evaluation")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=300)
    plt.close(figure)
    print(f"Saved figure: {args.output}")


if __name__ == "__main__":
    main(parse_args())
