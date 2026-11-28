"""下载并整理 ToolRL 官方 RL 训练数据（rlla_4k：ToolACE 2K + Hammer 1K + xLAM 1K）。

数据来自官方仓库 qiancheng0/ToolRL 的 dataset/rlla_4k_raw/rlla_rl.json，每条记录包含：
- instruction：system prompt，内含工具列表和输出格式要求
- input：对话历史（多步轨迹已被官方拆成单步，历史拼进这里）
- output：标准 assistant 回复，<think> 之后接 <tool_call> 和/或 <response>

与官方 rlla.py 预处理一致：固定 seed 打乱后留出 2% 作为 test。
官方用的打乱实现与这里不同，所以切分结果不会与官方逐条一致。
额外做了一步官方没有的过滤：ground truth 的 <tool_call> 无法逐行解析成 JSON 的样本
会让 reward 直接抛异常，这里提前剔除并打印数量。

运行（仓库根目录）：
uv run python experiments/toolrl/prepare_data.py
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any

import httpx

from reward import parse_tool_calls


RAW_URL = "https://raw.githubusercontent.com/qiancheng0/ToolRL/main/dataset/rlla_4k_raw/rlla_rl.json"
SPLIT_SEED = 31415  # 与官方预处理脚本相同的 seed
TEST_RATIO = 0.02


def download_raw(path: Path) -> None:
    """下载官方原始 JSON；本地已存在时跳过。"""
    if path.exists():
        print(f"已存在，跳过下载: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"下载 {RAW_URL}")
    with httpx.stream("GET", RAW_URL, follow_redirects=True, timeout=120.0) as response:
        response.raise_for_status()
        with path.open("wb") as file:
            for chunk in response.iter_bytes():
                file.write(chunk)
    print(f"已保存: {path} ({path.stat().st_size / 1e6:.1f} MB)")


def ground_truth_is_valid(output: str) -> bool:
    """检查 ground truth：含 <tool_call> 时每一行都必须是带 name/parameters 的 JSON 对象。"""
    if "<tool_call>" not in output:
        return "<response>" in output
    try:
        calls = parse_tool_calls(output)
    except Exception:
        return False
    return all(
        isinstance(call, dict) and isinstance(call.get("name"), str) and isinstance(call.get("parameters"), dict)
        for call in calls
    )


def normalize_row(index: int, row: dict[str, Any]) -> dict[str, Any] | None:
    """转成训练用的扁平格式；字段缺失或 ground truth 非法时返回 None。"""
    instruction = str(row.get("instruction") or "").strip()
    user_input = str(row.get("input") or "").strip()
    output = str(row.get("output") or "").strip()
    if not instruction or not user_input or not output or not ground_truth_is_valid(output):
        return None
    return {
        "id": str(index),
        "instruction": instruction,
        "input": user_input,
        "ground_truth": output,
        "has_tool_call": "<tool_call>" in output,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """把样本逐行写入 JSONL。"""
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    base_dir = Path(__file__).resolve().parent / "datasets"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=base_dir)
    args = parser.parse_args()

    raw_path = args.output_dir / "raw" / "rlla_rl.json"
    download_raw(raw_path)
    records = json.loads(raw_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise TypeError(f"期望 JSON 数组，实际是 {type(records).__name__}")

    rows = [row for index, record in enumerate(records) if (row := normalize_row(index, record))]
    print(f"原始 {len(records)} 条，过滤后 {len(rows)} 条（剔除 {len(records) - len(rows)} 条）")

    random.Random(SPLIT_SEED).shuffle(rows)
    num_test = max(1, int(len(rows) * TEST_RATIO))
    test_rows, train_rows = rows[:num_test], rows[num_test:]
    write_jsonl(args.output_dir / "train.jsonl", train_rows)
    write_jsonl(args.output_dir / "test.jsonl", test_rows)
    tool_ratio = sum(row["has_tool_call"] for row in train_rows) / max(1, len(train_rows))
    print(f"train {len(train_rows)} 条（含工具调用 {tool_ratio:.1%}），test {len(test_rows)} 条")


if __name__ == "__main__":
    main()
