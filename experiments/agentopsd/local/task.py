"""采集学生轨迹，用同策略技能教师打分并分配逐轮信用，构造训练数据。"""

import asyncio
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import numpy as np

from local.upstream import load_module

official = load_module("agentopsd", "train.py")


def installed_version(name):
    """返回包版本；包未安装时返回 ``unknown``。"""
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def run_metadata():
    """返回优化轮数、技能来源提交与 pytrio 版本，供运行记录使用。"""
    return {
        "ppo_epochs": official.PPO_EPOCHS,
        "skill_source_commit": official.SKILL_SOURCE_COMMIT,
        "pytrio_version": installed_version("pytrio"),
        "tracking_tags": ["alfworld", "agentopsd", "builtin-ppo"],
    }


def prepare(args):
    """从训练参数构造游戏列表、采样配置和技能提供器。

    args 是训练参数 Namespace。数据字段为 data_root、train_split、
    seed、max_train_games。采样字段为 group_size、max_turns、
    max_trajectory_tokens、max_action_tokens、temperature、top_p、
    include_admissible_actions、environment_asynchronous。
    skills_dir 指向含 skill_mapping.json 和技能文本的目录。

    返回 (games, config, skills)：games 是按 seed 打乱并按
    max_train_games 截取的 list[GameExample]，非正上限表示不截取。
    config 是 RolloutConfig，其中 max_assistant_tokens 来自 max_action_tokens。
    skills 是已读取映射和技能文本的 SkillProvider。不原地修改 args。
    """
    games = official.shuffled_games(
        args.data_root, args.train_split, args.seed, max_games=args.max_train_games
    )
    config = official.RolloutConfig(
        group_size=args.group_size,
        max_turns=args.max_turns,
        max_trajectory_tokens=args.max_trajectory_tokens,
        max_assistant_tokens=args.max_action_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        include_admissible_actions=args.include_admissible_actions,
        environment_asynchronous=args.environment_asynchronous,
    )
    return games, config, official.SkillProvider(args.skills_dir)


def build_training_datums(trajectories):
    """从已完成教师评分和优势分配的轨迹构造带动作掩码的训练数据。

    trajectories 是可重复遍历的 Trajectory 序列。每条轨迹含
    full_student_tokens、sequence_advantage、steps 和 turn_credits。
    steps 与 turn_credits 必须等长，每步用 action_start 和 logprobs
    定位动作 token。章节函数按输入顺序跳过 sequence_advantage 为零的轨迹。

    返回 list[TrainingDatum]。每项的 datum 保留
    model_input 及 target_tokens、logprobs、advantages，并补充
    float32 action_mask。掩码在完整轨迹上标记动作，再取 mask[1:]，
    与下一 token 预测目标对齐。没有非零优势轨迹时返回空列表。
    通过 replace 创建新的 TrainingDatum，不原地修改输入轨迹或原 Datum。
    """
    datums = official.build_training_datums(trajectories)
    active = [item for item in trajectories if item.sequence_advantage != 0.0]
    result = []
    for item, trajectory in zip(datums, active, strict=True):
        mask = np.zeros(len(trajectory.full_student_tokens), dtype=np.float32)
        for step, _ in zip(trajectory.steps, trajectory.turn_credits, strict=True):
            mask[step.action_start : step.action_start + len(step.logprobs)] = 1.0
        datum = official.trio.Datum(
            model_input=item.datum.model_input,
            loss_fn_inputs={**item.datum.loss_fn_inputs, "action_mask": mask[1:]},
        )
        result.append(replace(item, datum=datum))
    return result


def collect(args, sampler, tokenizer, games, config, skills, step):
    """选取当前 step 的游戏，采样、教师打分并分配优势，返回训练数据和指标。

    args 是训练参数 Namespace，使用 tasks_per_update、teacher_concurrency、
    gamma、reshape_lambda、weight_bound 和 epsilon。sampler 提供学生采样
    和 compute_logprobs_async 教师评分，tokenizer 用于构造提示。
    games 是非空 list[GameExample]，config 是 RolloutConfig，
    skills 是 SkillProvider，step 是从零开始的训练步数。
    从 step * tasks_per_update 起循环选取 tasks_per_update 个游戏。

    返回 (datums, metrics)：datums 是带 action_mask 的 list[TrainingDatum]，
    metrics 是 dict[str, float]，包含采样、教师评分、优势、跳步标记和耗时。
    没有可训练轨迹时 datums 为空，train/step_skipped 为 1.0。

    原地将 sampler.task_id 设为 local-step-{step}，作为本批策略快照标识。
    教师评分原地写入新采样轨迹的技能、证据和逐步 teacher_logprobs。
    优势分配原地写入 advantage、sequence_advantage、initial_belief、
    turn_credits 和逐步 turn_advantage。不更新模型权重，不重排 games。
    """
    started = perf_counter()
    sampler.task_id = f"local-step-{step}"
    batch = official.rollout_batch(
        sampler,
        tokenizer,
        official.take_batch(games, step * args.tasks_per_update, args.tasks_per_update),
        config,
        policy_snapshot_id=sampler.task_id,
    )
    rollout_seconds = perf_counter() - started
    started = perf_counter()
    # 教师打分复用更新前的采样器与模型权重，只追加技能提示。
    _, teacher_stats = asyncio.run(
        official.score_trajectories_async(
            sampler,
            tokenizer,
            batch.trajectories,
            skills,
            max_concurrency=args.teacher_concurrency,
        )
    )
    teacher_seconds = perf_counter() - started
    started = perf_counter()
    advantage_stats = official.assign_agentopsd_advantages(
        batch.trajectories,
        official.AgentOPSDConfig(
            gamma=args.gamma,
            reshape_lambda=args.reshape_lambda,
            weight_bound=args.weight_bound,
            epsilon=args.epsilon,
        ),
    )
    datums = build_training_datums(batch.trajectories)
    metrics = official.rollout_metrics(batch, advantage_stats, teacher_stats, datums)
    metrics.update(
        {
            "train/step_skipped": float(not datums),
            "time/rollout_seconds": rollout_seconds,
            "time/teacher_seconds": teacher_seconds,
            "time/reference_seconds": 0.0,
            "time/credit_seconds": perf_counter() - started,
        }
    )
    return datums, metrics
