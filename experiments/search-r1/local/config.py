"""解析本章训练参数和本地执行选项。"""

import argparse
from pathlib import Path
from local.sampling import bind_generation_batch
from local.tool_training import add_local_args

SEARCH_BACKENDS = ("deepseek", "wikipedia")


def parse_args(argv=None) -> argparse.Namespace:
    """解析训练超参数。"""
    base_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-steps",
        type=int,
        required=True,
        help="最多执行多少个 GRPO 训练 step",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=base_dir / "datasets" / "train.jsonl",
        help="训练数据 JSONL 文件路径",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=0,
        help="最多使用多少条训练问题；0 表示使用全部数据",
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen3.5-4B",
        help="本地基模",
    )
    parser.add_argument(
        "--resume-state",
        help="本地 checkpoint 目录，恢复权重、Adam 和 Torch RNG；本次步数和数据位置从零开始",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=32,
        help="LoRA rank",
    )
    parser.add_argument(
        "--questions-per-batch",
        type=int,
        default=8,
        help="每个训练 step 选取的问题数量",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=8,
        help="同一道问题采样的轨迹数量，用于计算组内相对 advantage",
    )
    parser.add_argument(
        "--max-search-calls",
        type=int,
        default=4,
        help="每条轨迹最多调用搜索工具的次数",
    )
    parser.add_argument(
        "--search-backend",
        choices=SEARCH_BACKENDS,
        default="deepseek",
        help="搜索后端：deepseek 官方 Search API，wikipedia 免费免密钥",
    )
    parser.add_argument(
        "--search-concurrency",
        type=int,
        default=None,
        help="不同轨迹之间的搜索并发；默认 deepseek=16、wikipedia=3",
    )
    parser.add_argument(
        "--search-count",
        type=int,
        choices=range(1, 51),
        default=3,
        metavar="1-50",
        help="DeepSeek Search 返回的网页条数；wikipedia 后端固定返回 Top 3",
    )
    parser.add_argument(
        "--search-timeout",
        type=float,
        default=None,
        help="单次搜索的超时秒数；默认 deepseek=60、wikipedia=15",
    )
    parser.add_argument(
        "--max-assistant-turns",
        type=int,
        default=6,
        help="每条轨迹最多生成的 assistant 回合数",
    )
    parser.add_argument(
        "--max-trajectory-tokens",
        type=int,
        default=8192,
        help="整条轨迹允许使用的最大 token 数",
    )
    parser.add_argument(
        "--max-assistant-tokens",
        type=int,
        default=1024,
        help="单个 assistant 回合最多生成的 token 数",
    )
    parser.add_argument(
        "--max-tool-response-tokens",
        type=int,
        default=1024,
        help="单次搜索结果最多保留的 token 数",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="rollout 采样温度；越高随机性越强",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="rollout 核采样的累积概率阈值",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=4e-5,
        help="Adam 优化器学习率",
    )
    parser.add_argument(
        "--beta1",
        type=float,
        default=0.9,
        help="Adam 优化器的一阶动量系数",
    )
    parser.add_argument(
        "--beta2",
        type=float,
        default=0.95,
        help="Adam 优化器的二阶动量系数",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=50,
        help=("每隔多少个 step 保存本地权重和优化器状态；" "0 表示只在训练结束时保存"),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="数据打乱、LoRA 初始化和 rollout 采样使用的随机种子",
    )
    parser.add_argument(
        "--run-name",
        default="search-r1-qwen35-4b",
        help="SwanLab 实验名称；模型保存目录由 --output-dir 指定",
    )
    parser.add_argument(
        "--swanlab-project",
        default="agentic-rl-lab-search-r1",
        help="SwanLab 项目名称",
    )
    parser.add_argument(
        "--swanlab-mode",
        choices=["online", "local", "offline", "disabled"],
        default="online",
        help="SwanLab 日志模式",
    )
    add_local_args(parser, "search-r1")
    return bind_generation_batch(parser.parse_args(argv), "search-r1")
