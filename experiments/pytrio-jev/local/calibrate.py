"""温度校准：在 calibration 划分上拟合标量温度 T，使候选分布的 NLL 最小。

p_T = softmax(logprob / T)，T 只改概率形状、不改 argmax。
搜索用 log T 上的黄金分割。

用法（仓库根目录）：
uv run --project local python experiments/pytrio-jev/local/calibrate.py --weights '<本地 adapter 目录>'
"""

import argparse
import asyncio
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

from common import load_sampler, resolve_identity
from local.upstream import load_module


def parse_args() -> argparse.Namespace:
    """解析本地校准参数，允许指定 calibration 划分的输入路径。"""
    source = load_module("pytrio-jev", "calibrate.py")
    parser = argparse.ArgumentParser(description="在 calibration 划分拟合本地模型温度")
    parser.add_argument("--base-model", default=source.DEFAULT_MODEL)
    parser.add_argument("--weights", default=None, help="本地 PEFT adapter 目录；省略则校准基座")
    parser.add_argument("--data", type=Path, default=source.DEFAULT_DATA,
                        help="用于拟合温度的 calibration 划分 JSONL 路径；不要使用 test 划分")
    parser.add_argument("--output", type=Path, default=source.DEFAULT_OUTPUT)
    parser.add_argument("--concurrency", type=int, default=15)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--logprob-chunk-size", type=int, default=64)
    return parser.parse_args()


async def calibrate(args: argparse.Namespace) -> None:
    """用原收集函数得到各字段 [候选数] logprob 与 gold 下标，复用 0.01–100 温度拟合。"""
    if args.concurrency < 1:
        raise ValueError("concurrency 必须大于 0")
    source = load_module("pytrio-jev", "calibrate.py")
    records = source.load_jsonl(args.data)
    if not records:
        raise ValueError("calibration 划分不能为空")
    identity = resolve_identity(args)
    sampler, tokenizer = load_sampler(args, identity=identity)
    instances = await source.collect_instances(sampler, source.Encoder(tokenizer), records, args.concurrency)
    if not instances or any(not np.isfinite(logits).all() for logits, _ in instances):
        raise ValueError("校准候选 logprob 必须非空且有限")
    before = source.mean_nll(instances, 1.0)
    temperature = source.fit_temperature(instances)
    after = source.mean_nll(instances, temperature)
    if not all(math.isfinite(value) for value in (temperature, before, after)) or temperature <= 0:
        raise FloatingPointError("校准温度或 NLL 非有限")
    result = {"format_version": 1, "temperature": temperature, "model_identity": identity,
              "weights": args.weights, "instances": len(instances),
              "nll_t1": before, "nll_fitted": after}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"校准实例：{len(instances)} 个字段（来自 {len(records)} 条记录）")
    print(f"NLL: T=1 → {before:.4f} | T={temperature:.6f} → {after:.4f}")
    print(f"写出 {args.output}")


if __name__ == "__main__":
    asyncio.run(calibrate(parse_args()))
