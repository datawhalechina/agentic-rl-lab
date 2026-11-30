"""GSPO 序列级裁剪损失，对应论文 arXiv:2507.18071 式 (5) 和式 (7)。

每条回答的重要性比率为有效 token 概率比的几何平均；整条回答共享一个
advantage 和裁剪结果。归约使用调用者提供的整批序列数。PyTorch 训练按各组的
``expected_group_size`` 求和，退化组和不完整组的缺额均保留在分母中。
"""

from __future__ import annotations

import torch
from torch.nn.utils.rnn import pad_sequence

# 序列比率的裁剪宽度只在这里定义；verl.yaml 的 clip_ratio_low/high 必须取同值，
# verl_registry 会校验。
CLIP_LOW = 3e-4
CLIP_HIGH = 4e-4


def gspo_loss(
    current_logprobs: torch.Tensor,
    sampling_logprobs: torch.Tensor,
    response_mask: torch.Tensor,
    advantages: torch.Tensor,
    normalization_sequences: int,
) -> torch.Tensor:
    """计算一个批次的序列级裁剪损失，并按整批序列数归约。

    两组 logprob 和 ``response_mask`` 的形状为 [回答数, 补齐后的 token 数]，
    ``advantages`` 的形状为 [回答数]。每条回答至少有一个有效 token。

    用 ``CLIP_LOW`` 和 ``CLIP_HIGH`` 裁剪序列比率，取裁剪前后目标的较小值。
    返回这些目标之和的负值除以 ``normalization_sequences``。
    采样 logprob 和 advantage 不参与梯度计算。
    """
    if current_logprobs.ndim != 2 or current_logprobs.shape[0] == 0:
        raise ValueError("expected a nonempty [responses, tokens] tensor")
    if current_logprobs.shape != sampling_logprobs.shape:
        raise ValueError("current/sampling logprob shapes must match")
    if response_mask.shape != current_logprobs.shape:
        raise ValueError("response mask must match logprob shape")
    if advantages.shape != (current_logprobs.shape[0],):
        raise ValueError("expected one advantage per complete response")
    if normalization_sequences < current_logprobs.shape[0]:
        raise ValueError("denominator must retain the original response count")

    mask = response_mask.bool()
    lengths = mask.sum(dim=-1)
    if bool((lengths == 0).any()):
        raise ValueError("empty completions must not enter the objective")

    # 先按 mask 归零，填充位置不参与序列比率的计算。
    delta = (current_logprobs.float() - sampling_logprobs.detach().float()).masked_fill(
        ~mask, 0.0
    )
    sequence_ratio = torch.exp(delta.sum(dim=-1) / lengths)
    advantage = advantages.detach().float()
    unclipped = sequence_ratio * advantage
    clipped = sequence_ratio.clamp(1.0 - CLIP_LOW, 1.0 + CLIP_HIGH) * advantage
    return -torch.minimum(unclipped, clipped).sum() / normalization_sequences


def loss_for_batch(
    current_logprobs, samples, original_samples=None, *, normalization_sequences=None
):
    """整理一个微批次的完整回答并计算 GSPO 损失。

    ``current_logprobs`` 与 ``samples`` 按回答一一对应。用各回答的
    ``completion_tokens`` 长度构造掩码，排除补齐 logprob 时添加的位置。

    用 ``normalization_sequences`` 指定整批分母。仅传 ``original_samples``
    时使用其长度，调用者须保证该长度已经包含所有应计入的回答位置；同时传入
    两项时，显式分母必须等于该长度。

    PyTorch 入口对各微批次使用同一个分母，分别反向传播，累积完梯度后更新一次参数。
    """
    if normalization_sequences is None:
        if original_samples is None:
            raise ValueError("需要过滤前的 normalization_sequences")
        normalization_sequences = len(original_samples)
    elif original_samples is not None and normalization_sequences != len(
        original_samples
    ):
        raise ValueError("显式分母与原始 rollout 数量不一致")
    current = pad_sequence(current_logprobs, batch_first=True)
    old = pad_sequence(
        [
            torch.as_tensor(
                s.sampling_logprobs, device=current.device, dtype=current.dtype
            )
            for s in samples
        ],
        batch_first=True,
    )
    lengths = torch.tensor(
        [len(s.completion_tokens) for s in samples], device=current.device
    )
    mask = (
        torch.arange(current.shape[1], device=current.device)[None, :]
        < lengths[:, None]
    )
    advantage = current.new_tensor([s.advantage for s in samples])
    return gspo_loss(
        current, old, mask, advantage, normalization_sequences=normalization_sequences
    )
