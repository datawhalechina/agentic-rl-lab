"""Human-readable, per-update audit of GiGPO comparisons and training selection."""

from __future__ import annotations

from typing import Any

from advantages import anchor_key
from rollout import Trajectory


def build_training_trace(
    trajectories: list[Trajectory], *, update: int, algorithm: str,
    gamma: float, step_weight: float, anchor_mode: str,
    selected_trajectories: set[tuple[str, int]],
) -> dict[str, Any]:
    """Snapshot computed advantages without changing the rollout or training data.

    Selection comes from the actual Datum batch, keyed by game-group occurrence
    and branch (a game may occur more than once in a batch). Anchor members are
    stored once per group, so repeated visits do not cause quadratic log growth.
    The caller writes this before training and confirms the optimizer result later.
    """
    anchors: dict[Any, dict[str, Any]] = {}
    records = []
    for trajectory_index, trajectory in enumerate(trajectories):
        trajectory_id = f"u{update}:t{trajectory_index}"
        selected = (trajectory.group_id, trajectory.group_index) in selected_trajectories
        has_completion = any(step.completion_tokens for step in trajectory.steps)
        record = {
            "trajectory_id": trajectory_id,
            "game_id": trajectory.example.id,
            "group_id": trajectory.group_id,
            "game_index": trajectory.game_index,
            "group_index": trajectory.group_index,
            "task": trajectory.task,
            "reward": trajectory.reward,
            "macro_advantage": trajectory.advantage,
            "won": trajectory.won,
            "stop_reason": trajectory.stop_reason,
            "selected_for_training": selected,
            "selection_reason": (
                "selected" if selected else
                "no_assistant_tokens" if not has_completion else
                "all_advantages_zero" if all(
                    abs(step.advantage) <= 1e-12
                    for step in trajectory.steps if step.completion_tokens
                ) else "not_selected"
            ),
            "steps": [],
        }
        for step in trajectory.steps:
            key = (trajectory.group_id, anchor_key(step, anchor_mode))
            if key not in anchors:
                anchors[key] = {
                    "anchor_id": f"u{update}:a{len(anchors)}",
                    "game_id": trajectory.example.id,
                    "group_id": trajectory.group_id,
                    "observation": step.observation,
                    "key_admissible_actions": (
                        sorted(set(step.admissible_actions))
                        if anchor_mode == "observation_actions" else None
                    ),
                    "members": [],
                }
            anchor = anchors[key]
            anchor["members"].append({
                "trajectory_id": trajectory_id,
                "step": step.index,
                "discounted_return": step.discounted_return,
            })
            included = selected and bool(step.completion_tokens)
            record["steps"].append({
                "step": step.index,
                "anchor_id": anchor["anchor_id"],
                "action": step.action,
                "admissible_actions": list(step.admissible_actions),
                "valid_action": step.valid_action,
                "reward": step.reward,
                "discounted_return": step.discounted_return,
                "macro_advantage": trajectory.advantage,
                "micro_advantage": step.micro_advantage,
                "weighted_micro_advantage": step_weight * step.micro_advantage,
                "advantage": step.advantage,
                "anchor_group_size": step.anchor_group_size,
                "completion_tokens": len(step.completion_tokens),
                "included_in_training": included,
                "has_training_signal": included and step.advantage != 0.0,
            })
        records.append(record)

    by_id = {}
    for anchor in anchors.values():
        members = anchor["members"]
        anchor["size"] = len(members)
        anchor["distinct_trajectories"] = len({item["trajectory_id"] for item in members})
        anchor["mean_discounted_return"] = sum(
            item["discounted_return"] for item in members
        ) / len(members)
        by_id[anchor["anchor_id"]] = anchor
    for record in records:
        for step in record["steps"]:
            step["anchor_mean_return"] = by_id[step["anchor_id"]]["mean_discounted_return"]

    return {
        "schema_version": 1,
        "type": "training_comparison",
        "update": update,
        "algorithm": algorithm,
        "gamma": gamma,
        "step_weight": step_weight,
        "anchor_mode": anchor_mode,
        "training_status": "prepared",
        "optimizer_steps": None,
        "selected_trajectory_count": sum(record["selected_for_training"] for record in records),
        "trajectories": records,
        "anchors": list(anchors.values()),
    }
