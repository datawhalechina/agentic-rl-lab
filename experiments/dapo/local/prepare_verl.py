"""把 DAPO-Math 训练集写成 verl 可直接读取的 JSONL。

按种子打乱题序，再按样本上限截断。prompt 由题面加输出格式后缀组成。

从仓库根目录运行：
uv run --project local python -m experiments.dapo.local.prepare_verl
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.dapo.data import shuffled_examples

# 在此定义题面后缀，避免导入 rollout.py 的采样依赖。
QUESTION_SUFFIX = (
    "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
)


def main(args):
    """按训练题序写出 verl JSONL，保留原题、答案和奖励分派所需的数据来源。"""
    examples = shuffled_examples(args.data, args.seed)
    if args.max_train_samples > 0:
        examples = examples[: args.max_train_samples]
    if not examples:
        raise ValueError("训练数据为空")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for index, example in enumerate(examples):
            row = {
                # 保留输入数据来源；data.py 在缺省时使用 math_dapo。
                # verl_native.yaml 通过 reward.reward_manager.name 配置 dapo 管理器。
                "data_source": example.data_source,
                # 先去除题面首尾空白，再追加输出格式后缀。
                "prompt": [
                    {"role": "user", "content": example.question.strip() + QUESTION_SUFFIX}
                ],
                "reward_model": {"style": "rule", "ground_truth": example.answer},
                "extra_info": {
                    "index": index,
                    "chapter": "dapo",
                    "id": example.id,
                    "question": example.question,
                    "answer": example.answer,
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
        default=ROOT / "experiments/dapo/datasets/train.jsonl",
        help="``experiments/dapo/prepare_data.py`` 生成的训练集",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=0,
        help="只保留前 N 道题（打乱后）；0 表示整份训练集",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="与 ``experiments/dapo/train.py`` 的 --seed 一致，用于打乱题序",
    )
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "data/train.jsonl"
    )
    main(parser.parse_args())
