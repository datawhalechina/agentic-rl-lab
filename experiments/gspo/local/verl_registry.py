"""向 verl 注册 GSPO 优势估计、序列裁剪损失和同步训练器。"""

# 对有效 token 的 logprob 差取均值并求 exp，再裁剪序列比率，按原始序列数归约。
# 本章设置：按 N−1 样本标准差加 1e-8 归一化；每轮只做一次优化器更新；整轮零优势时跳过。

from verl.trainer.ppo.core_algos import register_adv_est, register_policy_loss
from local.verl_runtime import grouped_advantages, loss_context
from local.verl_trainer import register_sync_trainer
from local.verl_logging import policy_statistics
from .task import group_advantages
from .loss import CLIP_HIGH, CLIP_LOW, gspo_loss


@register_adv_est("tutorial_gspo")
def advantages(token_level_rewards, response_mask, index, **kwargs):
    """按同题回答分组计算 GSPO 优势，并将优势广播到有效 token。"""
    return grouped_advantages(
        token_level_rewards, response_mask, index, group_advantages
    )


@register_policy_loss("tutorial_gspo")
def policy_loss(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    loss_agg_mode="seq-mean-token-mean",
    config=None,
    rollout_is_weights=None,
):
    """使用训练上下文的全局批量大小作分母，返回序列裁剪损失和诊断指标。

    损失乘数据并行大小后交给框架；反向传播和参数更新由框架负责。
    """
    dp_size, original_sequences, _ = loss_context(config, rollout_is_weights)
    if loss_agg_mode != "seq-mean-token-mean":
        raise ValueError("GSPO keeps the original sequence denominator")
    # 裁剪宽度只定义在 loss.py；verl.yaml 必须写同值，不一致时这里报错。
    clip_low, clip_high = float(config.clip_ratio_low), float(config.clip_ratio_high)
    if abs(clip_low - CLIP_LOW) > 1e-12 or abs(clip_high - CLIP_HIGH) > 1e-12:
        raise ValueError(
            f"verl.yaml 的 clip_ratio_low/high 必须等于 loss.py 的 "
            f"{CLIP_LOW}/{CLIP_HIGH}，实际为 {clip_low}/{clip_high}"
        )
    lengths = response_mask.sum(-1)
    if not bool(lengths.gt(0).all()):
        raise ValueError("Empty completions must not enter the GSPO objective")
    sequence_advantage = (advantages * response_mask).sum(-1) / lengths
    loss = gspo_loss(
        log_prob,
        old_log_prob,
        response_mask,
        sequence_advantage,
        normalization_sequences=original_sequences,
    )
    # 本轮原始回答全部保留：退化组目标为 0，仍计入完整批的分母。
    stats = policy_statistics(
        "gspo", log_prob, old_log_prob, advantages, response_mask, config
    )
    return loss * dp_size, stats


register_sync_trainer()
