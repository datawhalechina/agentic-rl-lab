"""把 GSPO 的 DAPO-Math 训练集写成 verl 可直接读取的 JSONL。

按训练题序写出 prompt、reward_model 和 extra_info 三列。
题面后缀由本章 AgentLoop 拼装，这里只保留问题本身。

从仓库根目录运行：
uv run --project local python -m experiments.gspo.local.prepare_verl
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from experiments.gspo.local.task import CHAPTER_DIR, load_examples


def main(args):
    """按 Torch 入口使用的题序写出 verl JSONL，每行保留题目和原始答案。"""
    examples = load_examples(args)
    if not examples:
        raise ValueError("训练数据为空")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for index, example in enumerate(examples):
            row = {
                "data_source": "tutorial_gspo",
                "prompt": [{"role": "user", "content": example.question}],
                "reward_model": {"style": "rule", "ground_truth": example.answer},
                "extra_info": {
                    "index": index,
                    "chapter": "gspo",
                    "question": example.question,
                    "example": asdict(example),
                },
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(examples)} 道题，写入 {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=CHAPTER_DIR / "datasets/train.jsonl",
        help="``experiments/gspo/prepare_data.py`` 生成的训练集；与 Torch 入口同一个文件",
    )
    parser.add_argument("--seed", type=int, default=42, help="打乱种子，与 prepare_data.py 的取值一致")
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=0,
        help="只保留打乱后的前 N 道题；0 表示整份训练集",
    )
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "data/train.jsonl"
    )
    main(parser.parse_args())
