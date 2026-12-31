# Adapted from experiments/alfworld/train.py; preserve PPO/token layout, add GiGPO and manifests.
"""Train matched-budget GRPO or GiGPO from the repository root.

uv run --extra alfworld python experiments/gigpo/train.py --algorithm gigpo --max-steps 200 --save-every 20
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import traceback
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np
import pytrio as trio
import swanlab
from tqdm import tqdm

from data import default_data_root, shuffled_games, take_batch
from disk_log import UpdateLog
from experiment import BASE_DIR, dataset_fingerprint, provenance, write_json
from rollout import (
    MAX_SEQUENCE_TOKENS,
    RolloutBatch,
    RolloutConfig,
    Trajectory,
    rollout_batch,
    trajectory_record,
)
from training_trace import build_training_trace
from resume import CORE_FILES, inherited_defaults, prepare_resume, print_checkpoints, read_parent


MAX_TRAIN_BATCH_SIZE = 128


@dataclass(frozen=True)
class TrainingDatum:
    """A PyTRIO Datum with packing and tracing metadata."""

    datum: trio.Datum
    num_tokens: int
    loss_tokens: int
    game_id: str
    group_id: str
    group_index: int
    step_count: int


def _path(value: str | Path) -> Path:
    return Path(os.path.expandvars(str(value))).expanduser().resolve()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse training, rollout, reward, and logging options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=default_data_root(),
    )
    parser.add_argument(
        "--train-split",
        choices=["train"],
        default="train",
    )
    parser.add_argument(
        "--max-train-games",
        type=int,
        default=0,
        help="最多使用多少局；0 表示使用完整训练 split",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=200,
        help="总训练迭代终点；续训时也表示总终点，不是新增轮数",
    )
    parser.add_argument(
        "--games-per-batch",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--rollout-games-per-chunk", type=int, default=1,
        help="同时采样的游戏数；默认逐游戏采样，收齐 games-per-batch 后才统一更新",
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--include-admissible-actions",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--environment-asynchronous",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--max-trajectory-tokens",
        type=int,
        default=MAX_SEQUENCE_TOKENS,
    )
    parser.add_argument(
        "--max-assistant-tokens",
        type=int,
        default=2048,
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen3.5-4B",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-6,
    )
    parser.add_argument(
        "--beta1",
        type=float,
        default=0.9,
    )
    parser.add_argument(
        "--beta2",
        type=float,
        default=0.95,
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--grad-clip-norm",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--ppo-clip-low",
        type=float,
        default=0.8,
    )
    parser.add_argument(
        "--ppo-clip-high",
        type=float,
        default=1.2,
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=20,
        help=(
            "每隔多少次 update 保存 state 和 sampler weights；"
            "0 关闭周期保存，额外指定的 checkpoint 和正常结束时的 final 仍保存"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--run-name",
        default=None,
    )
    parser.add_argument(
        "--swanlab-project",
        default="agentic-rl-lab-gigpo",
    )
    parser.add_argument(
        "--swanlab-mode",
        choices=["online", "local", "offline", "disabled"],
        default="online",
    )
    parser.add_argument("--algorithm", choices=["grpo", "gigpo"], default="gigpo")
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--step-weight", type=float, default=1.0)
    parser.add_argument("--anchor-mode", choices=["observation", "observation_actions"], default="observation")
    parser.add_argument(
        "--checkpoint-steps", type=int, nargs="*", default=[],
        help="额外保存 checkpoint 的迭代编号；默认无额外保存点",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume-manifest", type=_path, help="可选：从旧 run.json 续训；不传则从基座开始正常训练")
    resume_selection = parser.add_mutually_exclusive_group()
    resume_selection.add_argument("--resume-step", type=int, help="选择已保存的迭代编号；与 resume-state 二选一；均省略时选最新保存点")
    resume_selection.add_argument("--resume-state", help="选择 run.json 中记录的完整 Train checkpoint URI；与 resume-step 二选一")
    parser.add_argument(
        "--resume-allow-source-change", action="append", choices=CORE_FILES, default=[],
        help="仅在确认修复后显式允许指定文件改变；可重复，记录前后哈希，默认仍严格拒绝源码差异",
    )
    parser.add_argument("--list-checkpoints", action="store_true", help="只列出 resume-manifest 的保存点并退出，不读取游戏或调用云端")
    parser.add_argument("--dry-run", action="store_true", help="Validate local data and print the plan without contacting PyTRIO")
    preliminary, _ = parser.parse_known_args(argv)
    if preliminary.resume_manifest:
        parent = read_parent(preliminary.resume_manifest)
        parser.set_defaults(**inherited_defaults(parent, {action.dest for action in parser._actions}))
    args = parser.parse_args(argv)
    if args.resume_manifest and not args.run_name:
        args.run_name = f"{parent['config']['run_name']}-resume-{datetime.now():%Y%m%d-%H%M%S}"
    args.run_name = args.run_name or f"alfworld-{args.algorithm}-s{args.seed}"
    args.output_dir = _path(args.output_dir or BASE_DIR / "outputs" / args.run_name)
    args.data_root = _path(args.data_root)
    _validate_args(args)
    return args


def _validate_args(args: argparse.Namespace) -> None:
    if (args.resume_state is not None or args.list_checkpoints) and args.resume_manifest is None:
        raise ValueError("resume-state/list-checkpoints require resume-manifest")
    if args.resume_allow_source_change and args.resume_manifest is None:
        raise ValueError("resume-allow-source-change requires resume-manifest")
    if args.resume_step is not None and (args.resume_manifest is None or args.resume_step < 1):
        raise ValueError("resume-step requires resume-manifest and a positive saved iteration")
    if not 0 < args.gamma <= 1:
        raise ValueError("gamma must be in (0, 1]")
    if not math.isfinite(args.step_weight) or args.step_weight < 0:
        raise ValueError("step-weight must be finite and nonnegative")
    if any(step < 1 for step in args.checkpoint_steps):
        raise ValueError("checkpoint-steps must be positive")
    positive = {
        "max_steps": args.max_steps,
        "games_per_batch": args.games_per_batch,
        "group_size": args.group_size,
        "rollout_games_per_chunk": args.rollout_games_per_chunk,
        "max_episode_steps": args.max_episode_steps,
        "max_trajectory_tokens": args.max_trajectory_tokens,
        "max_assistant_tokens": args.max_assistant_tokens,
        "lora_rank": args.lora_rank,
    }
    for name, value in positive.items():
        if value < 1:
            raise ValueError(f"{name} 必须大于等于 1")
    if not 0.0 < args.ppo_clip_low <= 1.0 <= args.ppo_clip_high:
        raise ValueError("PPO clip 阈值必须满足 0 < low <= 1 <= high")
    if args.max_train_games < 0 or args.save_every < 0:
        raise ValueError("max_train_games 和 save_every 不能为负数")
    if args.max_trajectory_tokens > MAX_SEQUENCE_TOKENS:
        raise ValueError(
            f"max_trajectory_tokens 不能超过平台单序列上限 {MAX_SEQUENCE_TOKENS}"
        )
    rollout_batch_size = args.games_per_batch * args.group_size
    if rollout_batch_size > MAX_TRAIN_BATCH_SIZE:
        raise ValueError(
            f"games_per_batch * group_size 不能超过平台 batch 上限 "
            f"{MAX_TRAIN_BATCH_SIZE}"
        )
    if args.temperature < 0.0 or not 0.0 < args.top_p <= 1.0:
        raise ValueError("temperature 不能为负数，top_p 必须位于 (0, 1]")
    if args.learning_rate <= 0.0:
        raise ValueError("learning_rate 必须大于 0")


def validate_ppo_datum(datum: trio.Datum) -> None:
    """Validate PPO tensors locally for compatibility with PyTRIO 0.2.9."""
    length = datum.model_input.length
    expected = {"target_tokens": "int64", "logprobs": "float32", "advantages": "float32"}
    if length < 1 or set(datum.loss_fn_inputs) != set(expected):
        raise ValueError("PPO Datum needs nonempty input and target_tokens/logprobs/advantages")
    for name, dtype in expected.items():
        tensor = datum.loss_fn_inputs[name]
        if tensor.dtype != dtype or list(tensor.shape) != [length] or len(tensor.data) != length:
            raise ValueError(f"PPO {name} must have dtype {dtype} and shape [{length}]")
        if not all(math.isfinite(value) for value in tensor.data):
            raise ValueError(f"PPO {name} contains nonfinite values")


def build_trajectory_datum(
    trajectory: Trajectory,
    *,
    max_sequence_tokens: int,
) -> TrainingDatum:
    """Build a next-token PPO Datum from a complete tool trajectory.

    Append only the new assistant terminator and tool observation each turn.
    Environment tokens have zero old log probability and advantage. Assistant
    tokens keep their sampled log probabilities and the combined step advantage.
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
            raise ValueError(
                f"第 {step.index} 步 prompt 不是已有轨迹的前缀扩展"
            )

        full_tokens.extend(delta_environment)
        old_logprobs_by_token.extend([0.0] * len(delta_environment))
        advantages_by_token.extend([0.0] * len(delta_environment))

        full_tokens.extend(step.completion_tokens)
        old_logprobs_by_token.extend(step.logprobs)
        advantages_by_token.extend(
            [step.advantage] * len(step.completion_tokens)
        )
        assistant_token_count += len(step.completion_tokens)
        step_count += 1

    # Keep the final tool observation even if the assistant never replies.
    # It belongs to the context and receives zero training signal.
    if trajectory.next_prompt_tokens is not None:
        if trajectory.next_prompt_tokens[: len(full_tokens)] != full_tokens:
            raise ValueError("最终 tool observation 不是已有轨迹的前缀扩展")
        final_environment = trajectory.next_prompt_tokens[len(full_tokens) :]
        full_tokens.extend(final_environment)
        old_logprobs_by_token.extend([0.0] * len(final_environment))
        advantages_by_token.extend([0.0] * len(final_environment))

    if assistant_token_count == 0:
        raise ValueError("不能用没有 assistant token 的轨迹构造 Datum")
    if not (
        len(full_tokens)
        == len(old_logprobs_by_token)
        == len(advantages_by_token)
    ):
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
        len(input_tokens)
        == len(target_tokens)
        == len(old_logprobs)
        == len(advantages)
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
    validate_ppo_datum(datum)
    return TrainingDatum(
        datum=datum,
        num_tokens=len(input_tokens),
        loss_tokens=assistant_token_count,
        game_id=trajectory.example.id,
        group_id=trajectory.group_id,
        group_index=trajectory.group_index,
        step_count=step_count,
    )


def logical_step_count(trajectories: list[Trajectory]) -> int:
    """Count all completed steps, including those with zero advantage."""
    return sum(
        bool(step.completion_tokens)
        for trajectory in trajectories
        for step in trajectory.steps
    )


def build_training_datums(
    trajectories: list[Trajectory],
    *,
    max_sequence_tokens: int,
) -> list[TrainingDatum]:
    """Keep a trajectory if ANY step has nonzero advantage, even when macro is zero."""
    datums: list[TrainingDatum] = []
    for trajectory in trajectories:
        trainable_steps = [
            step for step in trajectory.steps if step.completion_tokens
        ]
        if not trainable_steps or all(abs(step.advantage) <= 1e-12 for step in trainable_steps):
            continue
        datums.append(
            build_trajectory_datum(
                trajectory,
                max_sequence_tokens=max_sequence_tokens,
            )
        )
    return datums


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def population_std(values: list[float]) -> float:
    return float(np.std(np.asarray(values, dtype=np.float64))) if values else 0.0


def rollout_metrics(
    batch: RolloutBatch,
    datums: list[TrainingDatum],
    logical_steps: int,
) -> dict[str, float]:
    """Summarize environment, reward, advantage, and trajectory metrics."""
    trajectories = batch.trajectories
    steps = [step for trajectory in trajectories for step in trajectory.steps]
    rewards = [trajectory.reward for trajectory in trajectories]
    advantages = [trajectory.advantage for trajectory in trajectories]
    logical_trajectories = sum(
        any(step.completion_tokens for step in trajectory.steps)
        for trajectory in trajectories
    )
    metrics = {
        "reward/mean": mean(rewards),
        "reward/success_rate": mean([float(item.won) for item in trajectories]),
        "rollout/steps_mean": mean(
            [float(len(trajectory.steps)) for trajectory in trajectories]
        ),
        "rollout/truncated_rate": mean(
            [float(item.truncated) for item in trajectories]
        ),
        "rollout/valid_tool_call_rate": mean(
            [float(step.valid_format) for step in steps]
        ),
        "rollout/admissible_action_rate": mean(
            [float(step.admissible) for step in steps]
        ),
        "rollout/valid_action_rate": mean(
            [float(step.valid_action) for step in steps]
        ),
        "rollout/invalid_actions_mean": mean(
            [float(item.invalid_action_count) for item in trajectories]
        ),
        "advantage/std": population_std(advantages),
        "advantage/groups": float(batch.advantage_stats.groups),
        "advantage/degenerate_group_rate": (
            batch.advantage_stats.degenerate_groups
            / max(batch.advantage_stats.groups, 1)
        ),
        "train/logical_steps": float(logical_steps),
        "train/logical_trajectories": float(logical_trajectories),
        "train/nonzero_trajectory_datums": float(len(datums)),
        "train/batch_size": float(len(datums)),
        "train/tokens": float(sum(item.num_tokens for item in datums)),
        "train/loss_tokens": float(sum(item.loss_tokens for item in datums)),
        "train/max_sequence_tokens": float(
            max((item.num_tokens for item in datums), default=0)
        ),
    }
    by_task: dict[str, list[float]] = defaultdict(list)
    for trajectory in trajectories:
        by_task[trajectory.example.task_type].append(float(trajectory.won))
    for task_type, values in sorted(by_task.items()):
        metrics[f"reward/success_rate/{task_type}"] = mean(values)
    return metrics


def merge_trainer_metrics(results: list[Any]) -> dict[str, float]:
    """Prefix the numeric metrics returned by PyTRIO with trainer."""
    values: dict[str, list[float]] = defaultdict(list)
    for result in results:
        for key, value in dict(result.metrics).items():
            if isinstance(value, (int, float, np.number)):
                values[key].append(float(value))
    merged: dict[str, float] = {}
    for key, items in values.items():
        merged[f"trainer/{key}"] = mean(items)
    return merged


def pick_mean_loss(metrics: dict[str, float]) -> float | None:
    for key in ("trainer/loss_mean", "trainer/loss/mean"):
        if key in metrics:
            return metrics[key]
    return None


def save_checkpoint(training_client: Any, name: str) -> dict[str, str]:
    """Save both the full training state and the sampler weights used for evaluation."""
    state = training_client.save_state(name=f"{name}-state").result()
    weights = training_client.save_weights_for_sampler(
        name=f"{name}-weights"
    ).result()
    print(f"Saved state: {state.path}")
    print(f"Saved sampler weights: {weights.path}")
    return {"state": state.path, "sampler_weights": weights.path}


def serializable_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def main(args: argparse.Namespace) -> None:
    """Run rollout, advantage computation, PPO backward, and optimizer updates."""
    if args.list_checkpoints:
        print_checkpoints(args.resume_manifest)
        return
    games = shuffled_games(
        args.data_root,
        args.train_split,
        args.seed,
        max_games=args.max_train_games,
    )
    manifest = {
        "type": "training_run", "status": "prepared", "config": serializable_config(args),
        "provenance": provenance(), "dataset_fingerprint": dataset_fingerprint(games),
        "game_order": [game.id for game in games], "checkpoints": [],
        "planned_trajectories": args.max_steps * args.games_per_batch * args.group_size,
        "completed_updates": 0, "optimizer_updates": 0,
        "training_trace": {"schema_version": 2, "file": "training_trace.json"},
        "rollout_samples": {"schema_version": 1, "file": "rollout_samples.json"},
    }
    resume_plan = prepare_resume(args, manifest) if args.resume_manifest else None
    start_update = resume_plan["checkpoint_update"] if resume_plan else 0
    if resume_plan:
        manifest["resume"] = {key: value for key, value in resume_plan.items()
                              if key not in {"rows", "checkpoints"}}
        manifest["checkpoints"] = resume_plan["checkpoints"]
        manifest["completed_updates"] = start_update
        manifest["optimizer_updates"] = resume_plan["optimizer_updates"]
        for name in ("training_trace", "rollout_samples"):
            manifest[name]["first_update"] = start_update + 1
            manifest[name]["history_manifest"] = str(args.resume_manifest)
            manifest[name]["history_through_update"] = start_update
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = args.output_dir / "run.json"
    write_json(manifest_path, manifest)
    metrics_path = args.output_dir / "metrics.jsonl"
    if resume_plan:
        with metrics_path.open("x", encoding="utf-8") as file:
            for row in resume_plan["rows"]:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    trace_file = manifest["training_trace"]["file"]
    trace_path = args.output_dir / trace_file
    trace_log = UpdateLog(trace_path, {
        "schema_version": 2, "type": "training_comparison_log",
        "run_name": args.run_name,
    }, start_update=start_update)
    samples_file = manifest["rollout_samples"]["file"]
    samples_path = args.output_dir / samples_file
    samples_log = UpdateLog(samples_path, {
        "schema_version": 1, "type": "training_rollout_samples",
        "run_name": args.run_name,
    }, start_update=start_update)

    def checkpoint(update: int, name: str) -> None:
        paths = save_checkpoint(training_client, name)
        manifest["checkpoints"].append({"update": update, **paths})
        write_json(manifest_path, manifest)

    tracking_started = False
    try:
        service_client = trio.ServiceClient()
        if resume_plan:
            print(f"Resuming after update {start_update}; target={args.max_steps}; state={resume_plan['state']}")
            training_client = service_client.create_training_client_from_state_with_optimizer(
                path=resume_plan["state"],
            )
        else:
            training_client = service_client.create_lora_training_client(
                base_model=args.base_model,
                rank=args.lora_rank,
                seed=args.seed,
            )
        tokenizer = training_client.get_tokenizer()

        rollout_config = RolloutConfig(
            group_size=args.group_size,
            max_steps=args.max_episode_steps,
            max_trajectory_tokens=args.max_trajectory_tokens,
            max_assistant_tokens=args.max_assistant_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            include_admissible_actions=args.include_admissible_actions,
            environment_asynchronous=args.environment_asynchronous,
            algorithm=args.algorithm, gamma=args.gamma,
            step_weight=args.step_weight, anchor_mode=args.anchor_mode,
            games_per_chunk=args.rollout_games_per_chunk,
        )
        adam_params = trio.AdamParams(
            learning_rate=args.learning_rate,
            beta1=args.beta1,
            beta2=args.beta2,
            weight_decay=args.weight_decay,
            grad_clip_norm=args.grad_clip_norm,
        )
        ppo_config = {
            "clip_low_threshold": args.ppo_clip_low,
            "clip_high_threshold": args.ppo_clip_high,
        }

        swanlab.init(
            project=args.swanlab_project,
            name=args.run_name,
            mode=args.swanlab_mode,
            config={**serializable_config(args), "resume_from_update": start_update},
            tags=["pytrio", "alfworld", args.algorithm],
        )
        tracking_started = True
        manifest["status"] = "running"
        write_json(manifest_path, manifest)
        with tqdm(total=args.max_steps, initial=start_update, desc="Training", unit="update") as progress:
            for update_index in range(start_update, args.max_steps):
                started = perf_counter()
                games_batch = take_batch(
                    games,
                    update_index * args.games_per_batch,
                    args.games_per_batch,
                )
                progress.set_postfix(phase="sampler", refresh=True)
                sampling_client = training_client.save_weights_and_get_sampling_client()

                progress.set_postfix(phase="rollout", refresh=True)
                with tqdm(
                    total=len(games_batch) * args.group_size,
                    desc=f"Update {update_index + 1} rollout",
                    unit="trajectory",
                    position=1,
                    leave=False,
                ) as rollout_progress:
                    batch = rollout_batch(
                        sampling_client,
                        tokenizer,
                        games_batch,
                        rollout_config,
                        progress_callback=rollout_progress.update,
                    )
                # Persist every sampled answer before filtering or training. IDs
                # match training_trace.json, including rejected/invalid samples.
                samples_log.append({
                    "update": update_index + 1,
                    "sampled_after_optimizer_updates": manifest["optimizer_updates"],
                    "trajectories": [
                        {
                            **trajectory_record(trajectory),
                            "trajectory_id": f"u{update_index + 1}:t{trajectory_index}",
                            "game_index": trajectory.game_index,
                        }
                        for trajectory_index, trajectory in enumerate(batch.trajectories)
                    ],
                })
                progress.set_postfix(phase="datums", refresh=True)
                logical_steps = logical_step_count(batch.trajectories)
                datums = build_training_datums(
                    batch.trajectories,
                    max_sequence_tokens=args.max_trajectory_tokens,
                )
                if len(datums) > MAX_TRAIN_BATCH_SIZE:
                    raise ValueError(
                        f"训练 Datum 数 {len(datums)} 超过平台 batch 上限 "
                        f"{MAX_TRAIN_BATCH_SIZE}"
                    )

                trace = build_training_trace(
                    batch.trajectories, update=update_index + 1,
                    algorithm=args.algorithm, gamma=args.gamma,
                    step_weight=args.step_weight, anchor_mode=args.anchor_mode,
                    selected_trajectories={(item.group_id, item.group_index) for item in datums},
                )
                trace["advantage_stats"] = asdict(batch.advantage_stats)
                trace_log.append(trace)

                progress.set_postfix(phase="backward", refresh=True)
                trainer_results = []
                if datums:
                    trainer_results.append(training_client.forward_backward(
                        [item.datum for item in datums],
                        loss_fn="ppo",
                        loss_fn_config=ppo_config,
                    ).result())
                    progress.set_postfix(phase="optimizer", refresh=True)
                    training_client.optim_step(adam_params).result()
                    manifest["optimizer_updates"] += 1

                trace["training_status"] = "completed" if datums else "skipped"
                trace["optimizer_steps"] = int(bool(datums))
                trace_log.replace_last(trace)
                manifest["completed_updates"] = update_index + 1
                if ((args.save_every > 0 and (update_index + 1) % args.save_every == 0)
                        or update_index + 1 in args.checkpoint_steps):
                    progress.set_postfix(phase="checkpoint", refresh=True)
                    checkpoint(
                        update_index + 1,
                        f"{args.run_name}-update-{update_index + 1}",
                    )

                metrics = rollout_metrics(
                    batch,
                    datums,
                    logical_steps,
                )
                metrics.update(merge_trainer_metrics(trainer_results))
                metrics.update({f"gigpo/{key}": float(value) for key, value in asdict(batch.advantage_stats).items()})
                metrics["train/optimizer_updates"] = manifest["optimizer_updates"]
                metrics["budget/prefill_tokens"] = sum(len(step.prompt_tokens) for tr in batch.trajectories for step in tr.steps)
                metrics["budget/sampled_tokens"] = sum(len(step.completion_tokens) for tr in batch.trajectories for step in tr.steps)
                metrics["train/update_skipped"] = float(not datums)
                metrics["time/update_seconds"] = perf_counter() - started
                with metrics_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps({
                        "update": update_index + 1, "game_ids": [g.id for g in games_batch],
                        "trace_file": trace_file, "samples_file": samples_file, **metrics,
                    }) + "\n")
                write_json(manifest_path, manifest)
                swanlab.log(metrics, step=update_index)

                loss = pick_mean_loss(metrics)
                loss_text = "skipped" if not datums else (
                    f"{loss:.4f}" if loss is not None else "missing"
                )
                progress.update(1)
                progress.set_postfix(
                    success=f"{metrics['reward/success_rate']:.3f}",
                    loss=loss_text,
                    step_s=f"{metrics['time/update_seconds']:.1f}",
                    refresh=True,
                )
                tqdm.write(
                    f"update={update_index + 1}/{args.max_steps} "
                    f"success={metrics['reward/success_rate']:.3f} "
                    f"reward={metrics['reward/mean']:.3f} "
                    f"valid_action={metrics['rollout/valid_action_rate']:.3f} "
                    f"mean_steps={metrics['rollout/steps_mean']:.2f} "
                    f"loss={loss_text}"
                )
                # Do not let next-round environment workers inherit the previous
                # batch's token arrays, training results or audit objects.
                del batch, datums, trace, trainer_results
                gc.collect()

        checkpoint(args.max_steps, f"{args.run_name}-final")
    except KeyboardInterrupt:
        manifest["status"] = "aborted"
        write_json(manifest_path, manifest)
        if tracking_started:
            swanlab.finish(state="aborted")
        raise
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = {"type": type(error).__name__, "message": str(error), "traceback_file": "error.log"}
        (args.output_dir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        write_json(manifest_path, manifest)
        if tracking_started:
            swanlab.finish(state="crashed", error=f"{type(error).__name__}: {error}")
        raise
    else:
        manifest["status"] = "completed"
        write_json(manifest_path, manifest)
        swanlab.finish()


if __name__ == "__main__":
    main(parse_args())
