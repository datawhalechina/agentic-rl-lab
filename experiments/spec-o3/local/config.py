"""SFT 与 RL 的实验参数。"""

import argparse
from pathlib import Path
from local.sampling import bind_generation_batch
from local.tool_training import add_local_args

BASE_MODEL = "Qwen/Qwen3.5-4B"


class _ModelRevisionAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        """记录模型版本，并标记该版本由用户显式指定。"""
        setattr(namespace, self.dest, values)
        namespace.model_revision_explicit = True


def parse_sft_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--base-model", default=BASE_MODEL, help="用于训练的 Qwen3.5 基座模型名称"
    )
    parser.add_argument(
        "--model-revision",
        default="main",
        help="所选模型的 Hugging Face 文件版本（commit、tag 或分支）",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).parent.parent / "datasets/sft"
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project-name", type=str, default="agentic-rl-lab-spec-o3")
    parser.add_argument("--run-name", type=str, default="spec-o3-sft")
    parser.add_argument(
        "--swanlab-mode", choices=["online", "local", "disabled"], default="online"
    )
    add_local_args(parser, "spec-o3", generation=False)
    return parser.parse_args(argv)


def parse_rl_args(argv=None):
    """解析 RL 参数并绑定生成批次；必须提供 SFT checkpoint 路径。"""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--state-path", required=True, help="SFT 保存的本地 PEFT checkpoint 目录"
    )
    parser.add_argument(
        "--resume-optimizer", action="store_true", help="同时恢复 RL 优化器状态"
    )
    parser.add_argument("--model-revision", default="main", action=_ModelRevisionAction)
    # 保留默认字段；恢复 SFT adapter 时，另区分用户指定的版本。
    parser.set_defaults(model_revision_explicit=False)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).parent.parent / "datasets/rl/bench_rl_train.jsonl",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-06)
    parser.add_argument("--clip-ratio", type=float, default=0.2)
    parser.add_argument("--format-penalty", type=float, default=0.2)
    parser.add_argument(
        "--save-every",
        type=int,
        default=100,
        help="每多少个累计 rollout step 保存本地权重和优化器状态，默认 100",
    )
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-seq-len", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project-name", default="agentic-rl-lab-spec-o3")
    parser.add_argument("--run-name", default="spec-o3-rl")
    parser.add_argument(
        "--swanlab-mode", choices=["online", "local", "disabled"], default="online"
    )
    add_local_args(parser, "spec-o3")
    return bind_generation_batch(parser.parse_args(argv), "spec-o3")
