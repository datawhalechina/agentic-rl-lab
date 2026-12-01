"""解析医疗 SFT 训练参数，汇总批次指标和 checkpoint 日志。"""

from local.distillation_ops import source_args
from local.upstream import load_module


def arguments(argv=None):
    """加载原医疗 SFT 脚本并解析本地训练参数。"""
    source = load_module("medical-opd", "02-medical-sft.py")
    return source, source_args(source, "medical-opd", argv, teacher=False, policy=False)


def metrics(args, batch, loss, elapsed, step, epoch):
    """汇总批次损失、token 数、截断数和训练速度。"""
    total_tokens = sum(item.total_tokens for item in batch)
    return {
        "train/loss": loss,
        "train/learning_rate": args.learning_rate,
        "train/epoch": epoch + 1,
        "train/step": step,
        "data/batch_size": len(batch),
        "data/total_tokens": total_tokens,
        "data/truncated_examples": sum(item.truncated for item in batch),
        "time/step_elapsed_time": elapsed,
        "time/tokens_per_second": total_tokens / elapsed,
    }


def checkpoint_log(paths, tag):
    """按标签生成状态和采样权重的日志字段。"""
    return {
        f"save/{tag}_state_path": paths["state"],
        f"save/{tag}_weights_path": paths["sampler_weights"],
    }
