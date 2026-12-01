"""GRPO 的 importance sampling、PPO 和 CISPO 损失。

分批计算 token_mean 时，各微批共用整轮有效回答 token 数作为分母。
CISPO 始终按有效 token 求和。
"""

import torch


def _tokens(current, sampled, advantages, mask):
    """校验输入形状，选出参与损失计算的 token。

    mask 的形状须与 logprob 相同。advantage 广播到该形状。
    旧策略 logprob 和 advantage 不参与反向传播。
    """
    if current.shape != sampled.shape:
        raise ValueError("当前与采样 logprob 必须同形")
    dtype = (
        torch.float32
        if current.dtype in (torch.float16, torch.bfloat16)
        else current.dtype
    )
    current = current.to(dtype=dtype)
    sampled = sampled.detach().to(device=current.device, dtype=dtype)
    advantages = torch.broadcast_to(
        advantages.detach().to(device=current.device, dtype=dtype), current.shape
    )
    if mask is None:
        mask = torch.ones_like(current, dtype=torch.bool)
    if mask.shape != current.shape or mask.dtype != torch.bool:
        raise ValueError("mask 必须是与 logprob 同形的 bool Tensor")
    # 先选 action token，再做 exp；被遮住的 prompt / padding 值不进入运算。
    current, sampled, advantages = current[mask], sampled[mask], advantages[mask]
    if not all(torch.isfinite(x).all() for x in (current, sampled, advantages)):
        raise ValueError("有效 token 的 logprob / advantage 存在非有限值")
    return current, sampled, advantages


def _reduce(losses, reduction, normalizer):
    """累加有效 token 的损失，或除以指定的正分母。

    token_mean 未提供 normalizer 时，以当前批的有效 token 数作分母。
    """
    if reduction == "sum":
        if normalizer is not None:
            raise ValueError("sum 不接受额外分母")
        return losses.sum()
    if reduction != "token_mean":
        raise ValueError("reduction 只能是 sum 或 token_mean")
    denominator = losses.numel() if normalizer is None else normalizer
    if denominator <= 0:
        raise ValueError("token_mean 需要正的完整批 token 数")
    return losses.sum() / denominator


def importance_sampling_loss(
    current, sampled, advantages, *, reduction, mask=None, normalizer=None
):
    """用当前策略与旧策略的概率比给 advantage 加权，再归约有效 token 的损失。"""
    current, sampled, advantages = _tokens(current, sampled, advantages, mask)
    ratio = (current - sampled).exp()
    return _reduce(-ratio * advantages, reduction, normalizer)


def ppo_loss(
    current, sampled, advantages, *, clip_range, reduction, mask=None, normalizer=None
):
    """逐 token 取裁剪前后两个加权目标的较小值，再归约其负值。"""
    if not 0 < clip_range < 1:
        raise ValueError("本地 PPO clip_range 必须在 (0, 1) 内，并由调用者显式指定")
    current, sampled, advantages = _tokens(current, sampled, advantages, mask)
    ratio = (current - sampled).exp()
    clipped = ratio.clamp(1 - clip_range, 1 + clip_range)
    objective = torch.minimum(ratio * advantages, clipped * advantages)
    return _reduce(-objective, reduction, normalizer)


def cispo_loss(current, sampled, advantages, *, clip_low=0.0, clip_high=4.0, mask=None):
    """将裁剪后的概率比作为固定权重，按 token 累加 CISPO 损失。

    权重不参与反向传播。梯度通过当前策略的 logprob 计算。
    """
    if not 0 <= clip_low <= clip_high or clip_high <= 0:
        raise ValueError("CISPO 要求 0 <= clip_low <= clip_high，且 clip_high > 0")
    current, sampled, advantages = _tokens(current, sampled, advantages, mask)
    weights = (current - sampled).exp().clamp(clip_low, clip_high).detach()
    return -(weights * current * advantages).sum()


def loss_for_batch(current_logprobs, samples, original_samples, *, args):
    """计算一个微批的 GRPO 损失。

    token_mean 的分母只统计整轮中 advantage 非零的回答 token。
    """
    current = torch.cat(current_logprobs)
    old = torch.cat(
        [
            torch.as_tensor(
                s.sampling_logprobs, device=current.device, dtype=current.dtype
            )
            for s in samples
        ]
    )
    advantage = current.new_tensor(
        [s.advantage for s in samples for _ in s.completion_tokens]
    )
    # 本章使用二元奖励，非退化组内每条回答的 advantage 都非零。
    normalizer = (
        sum(len(s.completion_tokens) for s in original_samples if s.advantage != 0.0)
        if args.reduction == "token_mean"
        else None
    )
    if args.loss_fn == "importance_sampling":
        return importance_sampling_loss(
            current, old, advantage, reduction=args.reduction, normalizer=normalizer
        )
    if args.loss_fn == "ppo":
        return ppo_loss(
            current,
            old,
            advantage,
            clip_range=args.ppo_clip,
            reduction=args.reduction,
            normalizer=normalizer,
        )
    if args.loss_fn == "cispo":
        return cispo_loss(
            current,
            old,
            advantage,
            clip_low=args.cispo_clip_low_threshold,
            clip_high=args.cispo_clip_high_threshold,
        )
    raise ValueError(f"未支持的 loss: {args.loss_fn}")
