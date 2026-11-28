"""读取 prepare_data.py 生成的本地 ToolRL 数据。"""

import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ToolExample:
    """保存一条单步工具调用样本。"""

    id: str
    instruction: str  # system prompt：工具列表 + 输出格式要求
    input: str  # user 消息：对话历史
    ground_truth: str  # 标准 assistant 回复（<think> + <tool_call>/<response>）
    has_tool_call: bool  # 标准答案是否包含工具调用


def load_examples(path: str | Path) -> list[ToolExample]:
    """从本地 JSONL 文件读取全部样本。"""
    examples: list[ToolExample] = []
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            examples.append(
                ToolExample(
                    id=str(row["id"]),
                    instruction=row["instruction"],
                    input=row["input"],
                    ground_truth=row["ground_truth"],
                    has_tool_call=bool(row["has_tool_call"]),
                )
            )
    return examples


def shuffled_examples(path: str | Path, seed: int) -> list[ToolExample]:
    """读取并按固定随机种子打乱训练样本。"""
    examples = load_examples(path)
    random.Random(seed).shuffle(examples)
    return examples


def take_batch(examples: list[ToolExample], start: int, batch_size: int) -> list[ToolExample]:
    """循环取出一个固定大小的训练批次。"""
    if not examples:
        return []
    return [examples[(start + offset) % len(examples)] for offset in range(batch_size)]
