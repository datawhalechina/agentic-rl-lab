"""把本章的优势估计与策略损失注册进 verl 的全局注册表。

verl 通过 ``VERL_USE_EXTERNAL_MODULES`` 指定本文件，在每个 worker 进程导入一次。
"""

# 按组标准化奖励，并注册本章的工具策略损失和组级裁判训练器。

import torch

from verl.trainer.ppo.core_algos import register_adv_est, register_policy_loss
from local.verl_runtime import grouped_advantages
from local.tool_verl import register_tool_trainer, tool_loss
from .verl_worker import TournamentActorWorker


def group_advantages(rewards):
    """按组内均值和样本标准差标准化奖励，返回列表。"""
    values = torch.tensor(rewards, dtype=torch.float32)
    return ((values - values.mean()) / (values.std(correction=1) + 1e-6)).tolist()


@register_adv_est("tutorial_tournament_grpo")
def advantages(token_level_rewards, response_mask, index, **kwargs):
    """按 index 分组计算优势，并按响应掩码展开到 token。"""
    return grouped_advantages(
        token_level_rewards, response_mask, index, group_advantages
    )


@register_policy_loss("tutorial_tournament_grpo")
def policy_loss(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    loss_agg_mode="token-mean",
    config=None,
    rollout_is_weights=None,
):
    """计算工具策略损失；不接受额外的 rollout 修正权重。"""
    if rollout_is_weights is not None:
        raise ValueError("本章使用原有 old logprob，不额外乘 rollout correction")
    return tool_loss(
        "tournament-grpo", old_log_prob, log_prob, advantages, response_mask, config
    )


register_tool_trainer("tournament-grpo", actor_worker_cls=TournamentActorWorker)
