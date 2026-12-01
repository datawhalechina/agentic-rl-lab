"""GRPO 监控量，通用键名沿用 ``experiments/grpo/03-grpo.py``。

CISPO 键名沿用 ``experiments/grpo/01-demo-sync.py``。
本地另含 ``train/data_cursor_consumed``。同一道题的一组回答构成一个 group。
"""

import torch


def rollout_metrics(groups, *, data_cursor_consumed=0):
    """汇总奖励、退化比例、生成长度和非零优势训练量。

    groups 至少包含一个采样组，每组至少包含一条回答。
    """
    samples = [sample for group in groups for sample in group]
    active = [sample for sample in samples if sample.advantage != 0.0]
    return {
        "reward": sum(sum(s.reward for s in group) / len(group) for group in groups)
        / len(groups),
        "frac_degenerate": sum(
            not any(s.advantage != 0.0 for s in group) for group in groups
        )
        / len(groups),
        "rollout/avg_gen_len": sum(len(s.completion_tokens) for s in samples)
        / len(samples),
        "datums": len(active),
        "train_tokens": sum(len(s.completion_tokens) for s in active),
        "train/data_cursor_consumed": float(data_cursor_consumed),
    }


def loss_statistics(current_logprobs, samples, *, clip_low=0.0, clip_high=4.0, on_device=False):
    """CISPO 的可加和统计量；分批累加后再求均值。"""
    stats = dict(
        ratio_sum=0.0,
        clipped_ratio_sum=0.0,
        clip_count=0.0,
        train_tokens=0.0,
        datum_tokens=0.0,
        loss_sum=0.0,
    )
    for values, sample in zip(current_logprobs, samples, strict=True):
        if sample.advantage == 0.0:
            continue
        current = values.detach().float()
        old = torch.as_tensor(
            sample.sampling_logprobs, device=current.device, dtype=current.dtype
        )
        ratio = (current - old).exp()
        clipped = ratio.clamp(clip_low, clip_high)
        stats["ratio_sum"] += ratio.sum()
        stats["clipped_ratio_sum"] += clipped.sum()
        stats["clip_count"] += (ratio != clipped).sum()
        stats["train_tokens"] += current.numel()
        # loss_mean 的分母包含 prompt 的右移占位：prompt 长度减一，再加回答长度。
        stats["datum_tokens"] += len(sample.prompt_tokens) - 1 + current.numel()
        stats["loss_sum"] += -(clipped * current * sample.advantage).sum()
    return stats if on_device else {key: float(value) for key, value in stats.items()}


def loss_metrics(stats, *, clip_low=0.0, clip_high=4.0):
    """将累加统计量转为 CISPO 展示指标；没有训练 token 时返回空字典。"""
    stats = {key: float(value) for key, value in stats.items()}
    count = stats["train_tokens"]
    if count == 0:
        return {}
    # loss_mean = loss_sum / datum_tokens，只用于展示，不参与反向传播。
    mean = stats["loss_sum"] / stats["datum_tokens"]
    return {
        "loss_mean": mean,
        "cispo/train_tokens": count,
        "cispo/clip_low_threshold": float(clip_low),
        "cispo/clip_high_threshold": float(clip_high),
        "cispo/ratio_mean": stats["ratio_sum"] / count,
        "cispo/clipped_ratio_mean": stats["clipped_ratio_sum"] / count,
        "cispo/clip_fraction": stats["clip_count"] / count,
    }
