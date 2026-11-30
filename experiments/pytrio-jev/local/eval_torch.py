"""五项基准评测：Jevbench Easy/Original/Hard + Typed Decision + ToolACE。

先选优、先校准，最后才读 test（评测集一律不进训练）。

用法（仓库根目录）：
uv run --project local python experiments/pytrio-jev/local/eval_torch.py
uv run --project local python experiments/pytrio-jev/local/eval_torch.py --weights '<本地 adapter 目录>' --calibration experiments/pytrio-jev/outputs/calibration.json
uv run --project local python experiments/pytrio-jev/local/eval_torch.py --weights '<本地 adapter 目录>' --suite typed_decisions
"""

import asyncio
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from calibration_state import checked_temperature, read_calibration
from common import inference_arguments, load_sampler, resolve_identity
from local.upstream import load_module


async def evaluate(source, args):
    """评测指定 suite，使用可选温度校准并写出 JSON 结果。"""
    state = read_calibration(args.calibration) if args.calibration else None
    identity = resolve_identity(args)
    temperature = checked_temperature(state, identity) if state else 1.0
    sampler, tokenizer = load_sampler(args, identity=identity)
    encoder = source.Encoder(tokenizer)
    names = list(source.SUITES) if args.suite == "all" else [args.suite]
    results = [
        await source.evaluate_suite(
            sampler, encoder, name, temperature, args.concurrency
        )
        for name in names
    ]
    source.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = args.tag or (f"trained-{int(time.time())}" if args.weights else "base")
    output = source.OUTPUT_DIR / f"eval-{tag}.json"
    result = {"weights": args.weights, "model_identity": identity,
              "temperature": temperature, "results": results}
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"写出 {output}")


if __name__ == "__main__":
    original = load_module("pytrio-jev", "eval.py")
    asyncio.run(evaluate(original, inference_arguments(original)))
