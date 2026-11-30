"""准备 ALFWorld 游戏并采集轨迹，构造 PPO 训练数据和指标。"""

from local.upstream import load_module
from experiments.alfworld.local.trajectory import build_training_datums

official = load_module("alfworld", "train.py")


def prepare(args):
    """返回按种子打乱的游戏和轨迹采样配置。"""
    games = official.shuffled_games(
        args.data_root, args.train_split, args.seed, max_games=args.max_train_games
    )
    config = official.RolloutConfig(
        group_size=args.group_size,
        max_steps=args.max_episode_steps,
        max_trajectory_tokens=args.max_trajectory_tokens,
        max_assistant_tokens=args.max_assistant_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        include_admissible_actions=args.include_admissible_actions,
        environment_asynchronous=args.environment_asynchronous,
    )
    return games, config


def collect(args, sampler, tokenizer, games, config, step):
    """按 step 选取游戏并采样，返回完整轨迹 Datum 列表和指标。"""
    batch = official.rollout_batch(
        sampler,
        tokenizer,
        official.take_batch(games, step * args.games_per_batch, args.games_per_batch),
        config,
    )
    # 奖励按同一游戏的轨迹计算 reward - mean(reward)，见
    # `experiments/alfworld/rollout.py`。
    datums = build_training_datums(
        batch.trajectories,
        max_sequence_tokens=args.max_trajectory_tokens,
    )
    metrics = official.rollout_metrics(
        batch, datums, official.logical_step_count(batch.trajectories)
    )
    metrics["train/update_skipped"] = float(not datums)
    return datums, metrics
