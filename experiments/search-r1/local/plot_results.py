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
    keys = ("search_backend", "search_concurrency", "search_timeout", "search_api",
            "search_count", "search_need_content", "search_text_field")
    if any(key not in item for item in (base, trained) for key in keys):
        raise ValueError("结果缺少搜索身份，请用当前入口重新评测")
    if base["search_backend"] not in ("deepseek", "wikipedia") or any(base[key] != trained[key] for key in keys):
        raise ValueError("搜索后端或搜索配置不一致")
    if base["search_backend"] == "deepseek" and (not base["search_api"] or base["search_text_field"] != "snippet"):
        raise ValueError("需要当前官方 Search API 结果，不能混入旧 Evidence 结果")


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


def metrics(summary: dict[str, Any], rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[float]]:
    """核对固定 70 题及来源，重算 Macro EM 和格式率，并返回题目身份。"""
    identities = {}
    sources: dict[str, list[float]] = {}
    for row in rows:
        if row["type"] != "trajectory" or row["id"] in identities:
            raise ValueError("轨迹类型错误或题目重复")
        identities[row["id"]] = (row["question"], row["answers"], row["data_source"])
        if type(row["exact_match"]) is not bool or type(row["valid_format"]) is not bool:
            raise ValueError("逐题 EM 和格式标记必须为布尔值")
        sources.setdefault(row["data_source"], []).append(float(row["exact_match"]))
    if len(rows) != 70 or summary["evaluated_examples"] != 70 or len(sources) != 7 or any(len(items) != 10 for items in sources.values()):
        raise ValueError("需要七个来源各十题的完整开发集")
    macro = sum(sum(items) / len(items) for items in sources.values()) / len(sources)
    rate = sum(row["valid_format"] for row in rows) / len(rows)
    return identities, [check_metric(summary["metrics"]["em/macro"], macro), check_metric(summary["metrics"]["format/rate"], rate)]


def main(args: argparse.Namespace) -> None:
    """检查模型、题目、搜索身份后，绘制 Macro EM 和格式率双面板图。"""
    base, base_rows = load_result(args.base)
    trained, trained_rows = load_result(args.checkpoint)
    check_identity(base, trained)
    base_ids, before = metrics(base, base_rows)
    trained_ids, after = metrics(trained, trained_rows)
    if base_ids != trained_ids:
        raise ValueError("两次评测的题目、答案或来源不一致")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for index, title in enumerate(("Macro Exact Match", "Valid Answer Format Rate")):
        axes[index].bar(["Base", "Checkpoint"], [before[index], after[index]])
        axes[index].set_title(title)
        axes[index].set_ylim(0, 1)
        axes[index].yaxis.set_major_formatter(PercentFormatter(1))
    figure.suptitle(f"Search-R1 · {base['search_backend']}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=300)
    plt.close(figure)
    print(f"Saved figure: {args.output}")


if __name__ == "__main__":
    main(parse_args())
