"""把本章的优势估计与策略损失注册进 verl 的全局注册表。

verl 通过 ``VERL_USE_EXTERNAL_MODULES`` 指定本文件，在每个 worker 进程导入一次。
"""

from verl.trainer.ppo.core_algos import register_adv_est, register_policy_loss
from local.verl_runtime import grouped_advantages
from local.tool_verl import register_tool_trainer, tool_loss


def group_advantages(rewards):
    """将非空奖励组减去组均值，返回每条奖励的优势。"""
    mean = sum(rewards) / len(rewards)
    return [reward - mean for reward in rewards]


@register_adv_est("tutorial_search_r1")
def advantages(token_level_rewards, response_mask, index, **kwargs):
    """按轨迹求和奖励、按 index 分组减均值，再按 response_mask 广播到 token。

    每组至少两条轨迹；返回同形状的优势与其副本。
    """
    return grouped_advantages(
        token_level_rewards, response_mask, index, group_advantages
    )


@register_policy_loss("tutorial_search_r1")
def policy_loss(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    loss_agg_mode="token-mean",
    config=None,
    rollout_is_weights=None,
):
    """对有效 token 计算未裁剪的 IS 损失，按全批轨迹数归一化。

    返回损失和诊断量；调用者须提供全批信息，不能传入额外 rollout 校正权重。
    """
    if rollout_is_weights is not None:
        raise ValueError("本章使用原有 old logprob，不额外乘 rollout correction")
    return tool_loss(
        "search-r1", old_log_prob, log_prob, advantages, response_mask, config
    )


register_tool_trainer("search-r1")
