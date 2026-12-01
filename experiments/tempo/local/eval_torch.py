"""用相同的工具协议评估 TEMPO actor 的 base model 或本地 adapter。

从仓库根目录评估 base model：

uv run --project local python experiments/tempo/local/eval_torch.py \
    --base-model Qwen/Qwen3.5-4B \
    --split all \
    --games-per-batch 16 \
    --output outputs/tempo-eval/base.jsonl \
    --swanlab-mode disabled

评估训练 checkpoint：

uv run --project local python experiments/tempo/local/eval_torch.py \
    --base-model Qwen/Qwen3.5-4B \
    --model-path '<本地 adapter 目录>' \
    --split all \
    --games-per-batch 16 \
    --output outputs/tempo-eval/checkpoint.jsonl \
    --swanlab-mode disabled
"""

from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    """使用 TEMPO 默认路径和参数调用 ALFWorld 评测入口。"""
    entry = runpy.run_path(str(ROOT / "experiments/alfworld/local/eval_torch.py"))
    values = list(sys.argv[1:] if argv is None else argv)
    args = entry["parse_args"](
        [
            "--data-root",
            str(ROOT / "experiments/tempo/datasets/alfworld"),
            "--max-assistant-tokens",
            "512",
            "--swanlab-project",
            "agentic-rl-lab-tempo",
            "--run-name",
            "tempo-alfworld-qwen35-4b-eval",
            "--output",
            str(ROOT / "experiments/tempo/eval_results/eval-results.jsonl"),
            *values,
        ]
    )
    args.chapter = "tempo"
    entry["main"](args)


if __name__ == "__main__":
    main()
