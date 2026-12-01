"""使用本地模型评测 base model 或 OPSD adapter 在 AIME 2025 上的表现。

先下载评测集（从仓库根目录运行）：

uv run --project local python experiments/opsd/00-datasets.py --only aime25

Base Model 评测：

uv run --project local python experiments/opsd/local/eval_torch.py \
    --val-n 12 \
    --max-tokens 38912 \
    --temperature 1.0 \
    --enable-thinking false \
    --output outputs/opsd-eval/aime25-base.jsonl

Adapter 评测：

uv run --project local python experiments/opsd/local/eval_torch.py \
    --val-n 12 \
    --max-tokens 38912 \
    --temperature 1.0 \
    --enable-thinking false \
    --model-path '<本地 adapter 目录>' \
    --output outputs/opsd-eval/aime25-sampler.jsonl

脚本报告 Average@N、Pass@N 和 boxed format rate。AIME 答案均为整数，
因此使用整数精确匹配，不额外依赖 math_verify。
"""

from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from local.eval_runtime import run_aime

if __name__ == "__main__":
    run_aime("opsd", script="00-eval-aime25.py")
