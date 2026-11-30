"""受限 softmax 推理：一次前向读出全部字段的候选分布。

把含 marker 骨架的完整 prompt 发给本地采样器。
在每个 marker 位置读下一个 token 的 top-k 分布，过滤到该字段候选符号后归一化。

用法（仓库根目录）：
uv run --project local python experiments/pytrio-jev/local/inference.py --weights '<本地 adapter 目录>'
省略 --weights 则评 base。
"""

import argparse
import ast
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from common import load_sampler
from local.upstream import load_module


def parse_args():
    """解析本地模型、输入数据及推理参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--logprob-chunk-size", type=int, default=64)
    return parser.parse_args()


def main(args):
    """加载输入或原脚本示例，逐条输出决策结果。"""
    source = load_module("pytrio-jev", "inference.py")
    sampler, tokenizer = load_sampler(args)
    encoder = source.Encoder(tokenizer)
    if args.input:
        records = source.load_jsonl(args.input)[: args.limit]
    else:
        # 示例记录写在 ``experiments/pytrio-jev/inference.py`` 的 main 里，这里从源码读出同一个字面量。
        tree = ast.parse(Path(source.__file__).read_text(encoding="utf-8"))
        records = next(
            ast.literal_eval(node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.List)
            and any(
                isinstance(target, ast.Name) and target.id == "records"
                for target in node.targets
            )
        )
    for record in records:
        print(f"\n=== {record['id']} ===")
        print(
            json.dumps(
                source.decide(sampler, encoder, record, args.temperature),
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main(parse_args())
