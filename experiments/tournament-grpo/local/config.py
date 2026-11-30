"""Tournament-GRPO 的训练参数与本地执行参数。"""

import argparse
from datetime import datetime
from pathlib import Path

from local.sampling import bind_generation_batch
from local.tool_training import add_local_args


def parse_args(argv=None) -> argparse.Namespace:
    """解析训练参数，补全输出目录并绑定生成批次。"""
    base = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--max-steps", type=int, required=True, help="累计训练步数")
    parser.add_argument("--data", type=Path, default=base / "datasets/train.jsonl")
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--questions-per-batch", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=32)
    # 原论文的全参数训练使用 1e-6；本章 LoRA 训练使用 4e-5。
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--save-every", type=int, default=10, help="每 N 步保存一次；最后一步总会保存"
    )
    parser.add_argument(
        "--run-name",
        default="tournament-grpo-" + datetime.now().strftime("%Y%m%d-%H%M%S"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="默认 experiments/tournament-grpo/outputs/<run-name>",
    )
    parser.add_argument(
        "--resume", type=Path, help="checkpoint-step-N.json：恢复权重、优化器和数据位置"
    )
    parser.add_argument("--swanlab-project", default="tournament-grpo")
    parser.add_argument(
        "--swanlab-mode",
        choices=("online", "local", "offline", "disabled"),
        default="online",
    )
    add_local_args(parser, "tournament-grpo")
    args = parser.parse_args(argv)
    args.output_dir = args.output_dir or base / "outputs" / args.run_name
    return bind_generation_batch(args, "tournament-grpo")
