"""TEMPO 的完整轨迹采样与 macro-step 分支采样。

这里收集 Datum 和指标，更新由 train_torch.py / train_verl.py 显式完成。
TDCollector 返回的终点在参数更新后才写入 StateStore。
"""

from __future__ import annotations

from local.upstream import load_module

official = load_module("tempo", "train.py")


def prepare(args):
    """准备打乱的游戏以及 warm-up 和 TD 阶段的采集器。"""
    games = official.shuffled_games(
        args.data_root, args.train_split, args.seed, max_games=args.max_train_games
    )
    config = official.RolloutConfig(
        branches=args.branches,
        macro_rounds=args.macro_rounds,
        max_episode_steps=args.max_episode_steps,
        max_trajectory_tokens=args.max_trajectory_tokens,
        max_assistant_tokens=args.max_assistant_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        include_admissible_actions=args.include_admissible_actions,
        environment_asynchronous=args.environment_asynchronous,
    )
    return games, WarmupCollector(args, config), TDCollector(args, config)


class WarmupCollector:
    """warm-up 阶段：完整轨迹 + Monte Carlo target，只更新 critic。"""

    def __init__(
        self, args: official.argparse.Namespace, rollout_config: official.RolloutConfig
    ) -> None:
        """保存参数，并将采样配置设为完整轨迹。"""
        self.args = args
        # warm-up 让 macro 边界退化为终局，即完整轨迹 rollout。
        self.config = official.replace(
            rollout_config, macro_rounds=args.max_episode_steps
        )

    def collect(
        self,
        sampling_client: official.Any,
        tokenizer: official.Any,
        games: list[official.Any],
        cursor: int,
        *,
        update_index: int,
        seed_offset: int,
    ):
        """收集完整轨迹与 critic Datum，返回数据、指标和游戏消耗数。"""
        args = self.args
        fresh = official.take_batch(games, cursor, args.warmup_games_per_batch)
        with official.tqdm(
            total=args.warmup_games_per_batch * args.branches,
            desc=f"Update {update_index + 1} warmup rollout",
            unit="trajectory",
            position=1,
            leave=False,
        ) as rollout_progress:
            groups = official.rollout_macro_steps(
                sampling_client,
                tokenizer,
                [],
                fresh,
                self.config,
                seed_offset=seed_offset,
                progress_callback=rollout_progress.update,
            )

        # 轨迹终局即 MC return；边界状态由 states.boundary_states 重建。
        # boundary_states 保留为导入函数名，避免被局部变量遮蔽。
        snapshots: list[official.MacroState] = []
        mc_returns: list[float] = []
        for group in groups:
            for trajectory in group.trajectories:
                won = 1.0 if trajectory.won else 0.0
                for state in official.boundary_states(
                    group.start_state,
                    trajectory,
                    macro_rounds=args.macro_rounds,
                    max_trajectory_tokens=args.max_trajectory_tokens,
                ):
                    snapshots.append(state)
                    mc_returns.append(won)

        requests: list[official.CriticRequest] = []
        kept: list[tuple[official.MacroState, float]] = []
        prompt_too_long = 0
        for index, (state, mc_return) in enumerate(
            zip(snapshots, mc_returns, strict=True)
        ):
            prompt = official.critic_prompt_for_state(
                tokenizer,
                state.messages,
                task=state.task,
                walkthrough=official.load_walkthrough(state.example.game_file),
            )
            if len(prompt) > official._critic_prompt_budget(args):
                prompt_too_long += 1
                continue
            kept.append((state, mc_return))
            requests.append(
                official.CriticRequest(
                    prompt_tokens=prompt,
                    num_samples=args.critic_samples,
                    seed=args.seed + seed_offset + index,
                )
            )

        batches = official.sample_critic_values(
            sampling_client,
            tokenizer,
            requests,
            max_tokens=args.critic_max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )

        datums: list[official.TrainingDatum] = []
        abs_errors: list[float] = []
        parse_failures = 0
        total_samples = 0
        estimates: list[float] = []
        outcomes: list[float] = []
        for (state, mc_return), samples in zip(kept, batches, strict=True):
            signals = official.assemble_critic_group(samples, mc_return)
            abs_errors.extend(signals.errors)
            parse_failures += signals.parse_failures
            total_samples += len(samples)
            if signals.mean_estimate is not None:
                estimates.append(signals.mean_estimate)
                outcomes.append(mc_return)
            datums.extend(
                official.build_critic_datums(
                    samples,
                    signals,
                    game_id=state.example.id,
                    group_index=state.macro_index,
                )
            )

        trajectories = [t for group in groups for t in group.trajectories]
        metrics: dict[str, float] = {
            "phase": 0.0,
            "warmup/success_rate": official.mean(
                [float(item.won) for item in trajectories]
            ),
            "warmup/steps_mean": official.mean(
                [float(len(item.steps)) for item in trajectories]
            ),
            "warmup/boundary_states": float(len(snapshots)),
            "target/mc_return_mean": official.mean(mc_returns),
            "critic/abs_error_mean": official.mean(abs_errors),
            "critic/parse_failure_rate": (
                parse_failures / total_samples if total_samples else 0.0
            ),
            "critic/prompt_too_long_rate": (
                prompt_too_long / len(snapshots) if snapshots else 0.0
            ),
            "critic/mean_estimate_mean": official.mean(estimates),
            "train/batch_size": float(len(datums)),
            "train/tokens": float(sum(item.num_tokens for item in datums)),
            "train/loss_tokens": float(sum(item.loss_tokens for item in datums)),
        }
        correlation = official.pearson(estimates, outcomes)
        if correlation is not None:
            metrics["critic/value_corr"] = correlation
        metrics.update(official._rollout_quality_metrics(trajectories))

        return datums, metrics, len(fresh)


class TDCollector:
    """TD 阶段：macro-step rollout + 生成式 critic bootstrap。"""

    def __init__(
        self, args: official.argparse.Namespace, rollout_config: official.RolloutConfig
    ) -> None:
        """保存采样配置并创建容量受限的状态存储。"""
        self.args = args
        self.config = rollout_config
        self.store = official.StateStore(args.state_store_capacity, seed=args.seed + 1)

    def collect(
        self,
        sampling_client: official.Any,
        tokenizer: official.Any,
        games: list[official.Any],
        cursor: int,
        *,
        update_index: int,
        seed_offset: int,
    ):
        """收集 macro-step、终点估值及起点 critic；入库由训练入口在更新后执行。"""
        args = self.args
        start_states = self.store.sample(args.states_per_batch)
        fresh_count = args.states_per_batch - len(start_states)
        fresh = (
            official.take_batch(games, cursor, fresh_count) if fresh_count > 0 else []
        )
        with official.tqdm(
            total=(len(start_states) + len(fresh)) * args.branches,
            desc=f"Update {update_index + 1} TD rollout",
            unit="branch",
            position=1,
            leave=False,
        ) as rollout_progress:
            groups = official.rollout_macro_steps(
                sampling_client,
                tokenizer,
                start_states,
                fresh,
                self.config,
                seed_offset=seed_offset,
                progress_callback=rollout_progress.update,
            )

        # ---- 终点估值：非终局分支的截断尾部由 critic 补齐 ----
        endpoint_requests: list[tuple[int, int, official.CriticRequest]] = []
        prompt_too_long = 0
        for game_index, group in enumerate(groups):
            for branch_index, trajectory in enumerate(group.trajectories):
                if trajectory.stop_reason == "macro_boundary":
                    prompt = official.critic_prompt_for_state(
                        tokenizer,
                        trajectory.messages,
                        task=trajectory.task,
                        walkthrough=official.load_walkthrough(
                            trajectory.example.game_file
                        ),
                    )
                    if len(prompt) > official._critic_prompt_budget(args):
                        prompt_too_long += 1
                        continue
                    endpoint_requests.append(
                        (
                            game_index,
                            branch_index,
                            official.CriticRequest(
                                prompt_tokens=prompt,
                                num_samples=args.endpoint_samples,
                                seed=(
                                    args.seed
                                    + seed_offset
                                    + game_index * 10_000
                                    + branch_index
                                ),
                            ),
                        )
                    )
        endpoint_batches = official.sample_critic_values(
            sampling_client,
            tokenizer,
            [request for _, _, request in endpoint_requests],
            max_tokens=args.critic_max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        endpoint_parse_failures = 0
        endpoint_values: list[float] = []
        for (game_index, branch_index, _), samples in zip(
            endpoint_requests, endpoint_batches, strict=True
        ):
            value, failures = official.endpoint_value(samples)
            groups[game_index].trajectories[branch_index].endpoint_value = value
            endpoint_parse_failures += failures
            endpoint_values.append(value)

        # ---- 信号拼装：actor return/G，随后同一起点的 critic 训练组 ----
        actor_signals: list[official.ActorSignals] = [
            official.assemble_actor_group(group) for group in groups
        ]
        critic_requests: list[official.CriticRequest] = []
        critic_states: list[tuple[official.MacroGroup, float]] = []
        start_prompt_too_long = 0
        for index, group in enumerate(groups):
            prompt = official.critic_prompt_for_state(
                tokenizer,
                group.start_state.messages,
                task=group.start_state.task,
                walkthrough=official.load_walkthrough(
                    group.start_state.example.game_file
                ),
            )
            if len(prompt) > official._critic_prompt_budget(args):
                start_prompt_too_long += 1
                continue
            critic_states.append((group, actor_signals[index].value_target))
            critic_requests.append(
                official.CriticRequest(
                    prompt_tokens=prompt,
                    num_samples=args.critic_samples,
                    seed=args.seed + seed_offset + 100_000 + index,
                )
            )
        critic_batches = official.sample_critic_values(
            sampling_client,
            tokenizer,
            critic_requests,
            max_tokens=args.critic_max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )

        datums: list[official.TrainingDatum] = []
        for group, signals in zip(groups, actor_signals, strict=True):
            datums.extend(
                official.build_actor_datums(
                    group,
                    signals,
                    max_sequence_tokens=args.max_trajectory_tokens,
                )
            )

        critic_signals: list[official.CriticSignals] = []
        abs_errors: list[float] = []
        parse_failures = 0
        total_samples = 0
        for (group, value_target), samples in zip(
            critic_states, critic_batches, strict=True
        ):
            signals = official.assemble_critic_group(samples, value_target)
            critic_signals.append(signals)
            abs_errors.extend(signals.errors)
            parse_failures += signals.parse_failures
            total_samples += len(samples)
            datums.extend(
                official.build_critic_datums(
                    samples,
                    signals,
                    game_id=group.start_state.example.id,
                    group_index=group.start_state.macro_index,
                )
            )

        # ---- 终点入库，供后续更新继续向前推进 ----
        saved_endpoints: list[official.MacroState] = []
        for group in groups:
            for trajectory in group.trajectories:
                state = official.endpoint_state(
                    group.start_state,
                    trajectory,
                    config=self.config,
                )
                if state is not None:
                    saved_endpoints.append(state)

        trajectories = [t for group in groups for t in group.trajectories]
        total_macro_boundary = sum(
            trajectory.stop_reason == "macro_boundary" for trajectory in trajectories
        )
        metrics: dict[str, float] = {
            "phase": 1.0,
            "td/store_size": float(len(self.store)),
            "td/new_endpoints": float(len(saved_endpoints)),
            "td/fresh_states": float(len(fresh)),
            "td/macro_index_mean": official.mean(
                [float(group.start_state.macro_index) for group in groups]
            ),
            "actor/segment_reward_mean": official.mean(
                [item.segment_reward for item in trajectories]
            ),
            "actor/terminal_won_rate": official.mean(
                [float(item.won) for item in trajectories]
            ),
            "actor/macro_boundary_rate": (
                total_macro_boundary / len(trajectories) if trajectories else 0.0
            ),
            "actor/degenerate_group_rate": official.mean(
                [float(signal.degenerate) for signal in actor_signals]
            ),
            "actor/value_target_mean": official.mean(
                [signal.value_target for signal in actor_signals]
            ),
            "actor/value_target_std": official.population_std(
                [signal.value_target for signal in actor_signals]
            ),
            "actor/value_gap_zero_reward": official.mean(
                [signal.zero_reward_value_std for signal in actor_signals]
            ),
            "critic/abs_error_mean": official.mean(abs_errors),
            "critic/parse_failure_rate": (
                parse_failures / total_samples if total_samples else 0.0
            ),
            "critic/endpoint_value_mean": official.mean(endpoint_values),
            "critic/endpoint_parse_failures": float(endpoint_parse_failures),
            "critic/prompt_too_long_rate": (
                (prompt_too_long + start_prompt_too_long) / max(2 * len(groups), 1)
            ),
            "train/actor_datums": float(sum(item.kind == "actor" for item in datums)),
            "train/critic_datums": float(sum(item.kind == "critic" for item in datums)),
            "train/batch_size": float(len(datums)),
            "train/tokens": float(sum(item.num_tokens for item in datums)),
            "train/loss_tokens": float(sum(item.loss_tokens for item in datums)),
        }
        metrics.update(official._rollout_quality_metrics(trajectories))

        return datums, metrics, saved_endpoints
