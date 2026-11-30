"""在 AIME25 上评测 GSPO base model 或传入的本地 LoRA 适配器。

Base model（从仓库根目录运行）：

uv run --project local python -m experiments.gspo.local.eval_torch

LoRA：

uv run --project local python -m experiments.gspo.local.eval_torch \
    --model-path '<本地 adapter 目录>' \
    --output eval-results/gspo-checkpoint.jsonl
"""

from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from local.eval_runtime import run_aime

if __name__ == "__main__":
    run_aime("gspo")
