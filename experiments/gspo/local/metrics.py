"""GSPO 的 rollout 与序列裁剪指标，Torch 与 verl 共用这些定义。"""

import torch

from .loss import CLIP_HIGH, CLIP_LOW


def _mean(values):
    """计算均值；没有观测值时返回 0。"""
    return sum(values) / len(values) if values else 0.0


def rollout_metrics(groups, *, data_cursor_consumed=0):
    """统计全部回答的奖励和长度，并单独统计非退化组的训练回答数。"""
    samples = [sample for group in groups for sample in group]
    train_groups = [group for group in groups if any(s.advantage != 0.0 for s in group)]
    active = [sample for group in train_groups for sample in group]
    if any(
        s.base_reward is None or s.correct is None or s.valid_format is None
        for s in samples
    ):
        raise ValueError("GSPO 指标需要保留 score_answer 返回的奖励与格式字段")
    lengths = [float(len(s.completion_tokens)) for s in samples]
    logprobs = [float(value) for s in samples for value in s.sampling_logprobs]
    return {
        "reward/base_mean": _mean([s.base_reward for s in samples]),
        "reward/shaped_mean": _mean([s.reward for s in samples]),
        "reward/accuracy": _mean([float(s.correct) for s in samples]),
        "reward/format_rate": _mean([float(s.valid_format) for s in samples]),
        "rollout/groups": float(len(groups)),
        "rollout/train_groups": float(len(train_groups)),
        "rollout/degenerate_groups": float(len(groups) - len(train_groups)),
        "rollout/completions": float(len(samples)),
        "rollout/train_completions": float(len(active)),
        "rollout/completion_tokens": float(sum(lengths)),
        "rollout/mean_completion_tokens": _mean(lengths),
        "rollout/max_completion_tokens": max(lengths, default=0.0),
        "rollout/mean_sampled_token_surprisal": -_mean(logprobs),
        "rollout/unique_completion_rate": _mean(
            [len({s.text for s in group}) / len(group) for group in groups]
        ),
        "train/datums": float(len(active)),
        "train/data_cursor_consumed": float(data_cursor_consumed),
    }


def loss_statistics(current_logprobs, samples, *, clip_low=None, clip_high=None):
    """返回可加和的分子，均值在完整逻辑 batch 汇总后计算。

    裁剪宽度缺省取 loss.py 的常量；verl 侧传入 config 值时由 verl_registry 校验一致。
    """
    clip_low = CLIP_LOW if clip_low is None else clip_low
    clip_high = CLIP_HIGH if clip_high is None else clip_high

    stats = dict(
        objective_sum=0.0,
        ratio_sum=0.0,
        sequence_clip_count=0.0,
        token_clip_count=0.0,
        train_sequences=0.0,
        train_tokens=0.0,
    )
    for values, sample in zip(current_logprobs, samples, strict=True):
        if sample.advantage == 0.0:
            continue
        current = values.detach().float()
        old = torch.as_tensor(
            sample.sampling_logprobs, device=current.device, dtype=current.dtype
        )
        ratio = (current - old).mean().exp()
        unclipped = ratio * sample.advantage
        clipped = ratio.clamp(1 - clip_low, 1 + clip_high) * sample.advantage
        # 只有裁剪后目标更小时，min 分支才实际采用裁剪。
        clip = float(clipped < unclipped)
        stats["objective_sum"] += torch.minimum(unclipped, clipped).item()
        stats["ratio_sum"] += ratio.item()
        stats["sequence_clip_count"] += clip
        stats["token_clip_count"] += clip * current.numel()
        stats["train_sequences"] += 1
        stats["train_tokens"] += current.numel()
    return stats


def loss_metrics(stats, *, normalization_sequences, normalization_tokens):
    """用整轮回答数和 token 数汇总损失与裁剪率；无有效回答时返回空字典。"""
    n = stats["train_sequences"]
    if n == 0:
        return {}
    return {
        "gspo/loss": -stats["objective_sum"] / normalization_sequences,
        "gspo/seq_ratio_mean": stats["ratio_sum"] / n,
        "gspo/sequence_clip_fraction": stats["sequence_clip_count"]
        / normalization_sequences,
        "gspo/token_clip_fraction": stats["token_clip_count"] / normalization_tokens,
        "gspo/train_sequences": n,
        "gspo/normalization_sequences": float(normalization_sequences),
        "gspo/active_sequence_fraction": n / normalization_sequences,
        "gspo/train_tokens": stats["train_tokens"],
        "gspo/normalization_tokens": float(normalization_tokens),
        "gspo/active_token_fraction": stats["train_tokens"] / normalization_tokens,
    }
