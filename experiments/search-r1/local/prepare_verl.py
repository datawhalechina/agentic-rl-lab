"""按训练取题顺序生成 verl 使用的 JSONL。"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from local.upstream import load_module


def main(args):
    """按参数生成分轮取样的 verl 训练 JSONL；空数据时报错。"""
    data = load_module("search-r1", "data.py")
    examples = data.shuffled_examples(args.data, args.seed)
    if args.max_train_samples > 0:
        examples = examples[: args.max_train_samples]
    if not examples:
        raise ValueError("训练数据为空，请运行 experiments/search-r1/prepare_data.py")
    stream = [
        example
        for step in range(args.max_steps)
        for example in data.take_batch(
            examples, step * args.questions_per_batch, args.questions_per_batch
        )
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream_file:
        for index, example in enumerate(stream):
            row = {
                "data_source": "tutorial_search_r1",
                "prompt": [{"role": "user", "content": example.question}],
                "reward_model": {"style": "rule", "ground_truth": ""},
                "extra_info": {"index": index, "example": asdict(example)},
            }
            stream_file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(stream)} 道问题，{args.max_steps} 轮，写入 {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets/train.jsonl",
    )
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--questions-per-batch", type=int, default=8)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "data/train.jsonl"
    )
    main(parser.parse_args())
