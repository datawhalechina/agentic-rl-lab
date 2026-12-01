"""把完整轨迹转换成训练 Datum，并检查 token 长度。"""

from __future__ import annotations

import numpy as np
import pytrio as trio

from local.upstream import load_module

official = load_module("alfworld", "train.py")
TrainingDatum = official.TrainingDatum
Trajectory = official.Trajectory


def build_trajectory_datum(
    trajectory: Trajectory,
    *,
    max_sequence_tokens: int,
) -> TrainingDatum:
    """把完整工具轨迹构造成一个 PPO Datum，target 为输入 token 右移一位。

    每轮 prompt 相对上一轮只增加 assistant 闭合符和 tool observation。
    这些环境 token 的 old logprob 与 advantage 均为 0；assistant completion
    使用采样时保存的 old logprob 和整条轨迹的 group-relative advantage。
    """
    if not trajectory.steps:
        raise ValueError("不能用空轨迹构造 Datum")

    full_tokens: list[int] = []
    old_logprobs_by_token: list[float] = []
    advantages_by_token: list[float] = []
    assistant_token_count = 0
    step_count = 0

    for step in trajectory.steps:
        if not step.prompt_tokens:
            raise ValueError(f"第 {step.index} 步 prompt 不能为空")
        if not step.completion_tokens:
            continue
        if len(step.completion_tokens) != len(step.logprobs):
            raise ValueError(
                f"第 {step.index} 步 completion token 与 old logprob 长度不一致"
            )

        if not full_tokens:
            delta_environment = step.prompt_tokens
        elif step.prompt_tokens[: len(full_tokens)] == full_tokens:
            delta_environment = step.prompt_tokens[len(full_tokens) :]
        else:
            raise ValueError(f"第 {step.index} 步 prompt 不是已有轨迹的前缀扩展")

        full_tokens.extend(delta_environment)
        old_logprobs_by_token.extend([0.0] * len(delta_environment))
        advantages_by_token.extend([0.0] * len(delta_environment))

        full_tokens.extend(step.completion_tokens)
        old_logprobs_by_token.extend(step.logprobs)
        advantages_by_token.extend([trajectory.advantage] * len(step.completion_tokens))
        assistant_token_count += len(step.completion_tokens)
        step_count += 1

    # 最后一次工具返回后没有新的 assistant token，这些环境 token 仍留在
    # 完整轨迹中，训练信号为 0。
    if trajectory.next_prompt_tokens is not None:
        if trajectory.next_prompt_tokens[: len(full_tokens)] != full_tokens:
            raise ValueError("最终 tool observation 不是已有轨迹的前缀扩展")
        final_environment = trajectory.next_prompt_tokens[len(full_tokens) :]
        full_tokens.extend(final_environment)
        old_logprobs_by_token.extend([0.0] * len(final_environment))
        advantages_by_token.extend([0.0] * len(final_environment))

    if assistant_token_count == 0:
        raise ValueError("不能用没有 assistant token 的轨迹构造 Datum")
    if not (len(full_tokens) == len(old_logprobs_by_token) == len(advantages_by_token)):
        raise ValueError("完整轨迹的 token、logprob 和 advantage 长度不一致")
    if len(full_tokens) > max_sequence_tokens:
        raise ValueError(
            f"轨迹为 {len(full_tokens)} tokens，超过上限 {max_sequence_tokens}"
        )

    input_tokens = full_tokens[:-1]
    target_tokens = full_tokens[1:]
    old_logprobs = old_logprobs_by_token[1:]
    advantages = advantages_by_token[1:]
    if not (
        len(input_tokens) == len(target_tokens) == len(old_logprobs) == len(advantages)
    ):
        raise ValueError("Datum input/target/logprobs/advantages 长度不一致")

    datum = trio.Datum(
        model_input=trio.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={
            "target_tokens": np.asarray(target_tokens, dtype=np.int64),
            "logprobs": np.asarray(old_logprobs, dtype=np.float32),
            "advantages": np.asarray(advantages, dtype=np.float32),
        },
    )
    return TrainingDatum(
        datum=datum,
        num_tokens=len(input_tokens),
        loss_tokens=assistant_token_count,
        game_id=trajectory.example.id,
        group_index=trajectory.group_index,
        step_count=step_count,
    )


def build_training_datums(
    trajectories: list[Trajectory],
    *,
    max_sequence_tokens: int,
) -> list[TrainingDatum]:
    """每条轨迹构造一个 Datum，并跳过 advantage 为零的轨迹。"""
    datums: list[TrainingDatum] = []
    for trajectory in trajectories:
        trainable_steps = [step for step in trajectory.steps if step.completion_tokens]
        if not trainable_steps or abs(trajectory.advantage) <= 1e-12:
            continue
        datums.append(
            build_trajectory_datum(
                trajectory,
                max_sequence_tokens=max_sequence_tokens,
            )
        )
    return datums
