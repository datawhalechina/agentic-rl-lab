"""向 verl 注册 GRPO 优势估计、IS / PPO / CISPO 损失和同步训练器。"""

# 优势减均值但不除标准差。每轮更新一次，整轮零优势时跳过。

from verl.trainer.ppo.core_algos import register_adv_est, register_policy_loss
from local.verl_runtime import grouped_advantages, loss_context
from local.verl_trainer import register_sync_trainer
from local.verl_logging import policy_statistics
from .task import group_advantages
from .loss import importance_sampling_loss, ppo_loss, cispo_loss


@register_adv_est("tutorial_grpo")
def advantages(token_level_rewards, response_mask, index, **kwargs):
    """按 index 分组计算减均值优势，并返回有效 token 上的优势和副本。"""
    # 优势为 r - mean(r)。
    return grouped_advantages(
        token_level_rewards, response_mask, index, group_advantages
    )


@register_policy_loss("tutorial_grpo_is")
def policy_loss(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    loss_agg_mode="token-mean",
    config=None,
    rollout_is_weights=None,
):
    """计算 IS 策略损失和统计量；仅支持 token 求和或按整轮 token 数求均值。"""
    dp_size, _, token_count = loss_context(config, rollout_is_weights)
    if loss_agg_mode not in ("token-sum", "token-mean"):
        raise ValueError("Choose token-sum or token-mean explicitly")
    loss = importance_sampling_loss(
        log_prob,
        old_log_prob,
        advantages,
        mask=response_mask.bool(),
        reduction="sum" if loss_agg_mode == "token-sum" else "token_mean",
        normalizer=token_count if loss_agg_mode == "token-mean" else None,
    )
    # 抵消 FSDP 的 DP 梯度平均；已使用全局分母，不再除 microbatch 数。
    stats = policy_statistics(
        "grpo", log_prob, old_log_prob, advantages, response_mask, config
    )
    return loss * dp_size, stats


@register_policy_loss("tutorial_grpo_ppo")
def ppo_policy_loss(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    loss_agg_mode="token-mean",
    config=None,
    rollout_is_weights=None,
):
    """计算裁剪 PPO 策略损失和统计量，并补偿数据并行梯度平均。"""
    dp_size, _, token_count = loss_context(config, rollout_is_weights)
    if loss_agg_mode not in ("token-sum", "token-mean"):
        raise ValueError("PPO reduction is token-sum or token-mean")
    loss = ppo_loss(
        log_prob,
        old_log_prob,
        advantages,
        mask=response_mask.bool(),
        clip_range=config.clip_ratio,
        reduction="sum" if loss_agg_mode == "token-sum" else "token_mean",
        normalizer=token_count if loss_agg_mode == "token-mean" else None,
    )
    stats = policy_statistics(
        "grpo", log_prob, old_log_prob, advantages, response_mask, config
    )
    return loss * dp_size, stats


@register_policy_loss("tutorial_grpo_cispo")
def cispo_policy_loss(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    loss_agg_mode="token-sum",
    config=None,
    rollout_is_weights=None,
):
    """计算 token 求和的 CISPO 损失和统计量，并补偿数据并行梯度平均。"""
    dp_size, _, _ = loss_context(config, rollout_is_weights)
    if loss_agg_mode != "token-sum":
        raise ValueError("CISPO uses the original callback's token sum")
    loss = cispo_loss(
        log_prob,
        old_log_prob,
        advantages,
        mask=response_mask.bool(),
        clip_low=config.clip_ratio_low,
        clip_high=config.clip_ratio_high,
    )
    stats = policy_statistics(
        "grpo", log_prob, old_log_prob, advantages, response_mask, config
    )
    return loss * dp_size, stats


register_sync_trainer()
