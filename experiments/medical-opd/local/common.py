"""准备医疗蒸馏各阶段的数据、教师和任务调度，汇总训练指标。"""

import argparse
import asyncio
import math

import numpy as np
import pytrio as trio

from local.distillation_ops import BaseTeacher, load_teacher, source_args
from local.sampling import make_torch_sampler
from local.upstream import load_module


def arguments(argv=None):
    """按阶段和模式加载原脚本，返回脚本及解析后的参数。"""
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument(
        "--stage", choices=("medical", "ceval", "multi"), default="medical"
    )
    selector.add_argument("--mode", choices=("sync", "async"), default="async")
    selected, rest = selector.parse_known_args(argv)
    filenames = {
        "medical": f"03-medical-opd-{selected.mode}.py",
        "ceval": "04-ceval-opd-async.py",
        "multi": "05-interleaved-multi-teacher-opd.py",
    }
    source = load_module("medical-opd", filenames[selected.stage])
    args = source_args(source, "medical-opd", rest)
    args.stage, args.mode = selected.stage, selected.mode
    return source, args


def prepare_data(source, args):
    """加载阶段数据，返回数据集、任务顺序和计划步数。"""
    if args.stage == "multi":
        rows = {
            "medical": source.load_medical_prompts(args),
            "ceval": source.load_ceval_prompts(args),
        }
        schedule = source.build_task_schedule(args)
        total = source.resolve_total_steps(
            args, len(rows["medical"]), len(rows["ceval"])
        )
    else:
        load_rows = (
            source.load_medical_prompts
            if args.stage == "medical"
            else source.load_ceval_prompts
        )
        rows = {args.stage: load_rows(args)}
        schedule = (args.stage,)
        total = args.steps or math.ceil(len(rows[args.stage]) / args.batch_size)
    return rows, schedule, total


def experiment_metadata(source, args, datasets, schedule, total_steps):
    """返回写入 run_config.json 的数据规模、计划步数与任务顺序。"""
    config = {"total_steps": total_steps, "task_schedule": schedule}
    if args.stage == "multi":
        counts = source.count_scheduled_steps(schedule, total_steps)
        config.update(
            medical_dataset_size=len(datasets["medical"]),
            ceval_dataset_size=len(datasets["ceval"]),
            scheduled_medical_steps=counts["medical"],
            scheduled_ceval_steps=counts["ceval"],
        )
    else:
        config["dataset_size"] = len(datasets[args.stage])
        if args.stage == "ceval":
            config["optimizer_state_restored"] = False
    return config


def teachers(args, model, tokenizer, sampler):
    """按阶段构造教师采样器，并检查独立教师与学生的词表一致。"""
    result = {"ceval": BaseTeacher(sampler, model)}
    if args.stage in {"medical", "multi"}:
        base = (
            args.medical_teacher_base_model
            if args.stage == "multi"
            else args.teacher_base_model
        )
        path = (
            args.medical_teacher_model_path
            if args.stage == "multi"
            else args.teacher_model_path
        )
        teacher_model, teacher_tokenizer = load_teacher(base, path, args)
        if tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
            raise ValueError("OPD 对同一 token ID 打分，student/teacher 词表必须一致")
        result["medical"] = make_torch_sampler(teacher_model, teacher_tokenizer, args, device=next(teacher_model.parameters()).device, role="teacher")
    elif (
        args.teacher_base_model != args.base_model or args.teacher_revision is not None
    ):
        # teacher 显式指定了同名基座的别的版本，同样交给 load_teacher 解析。
        teacher_model, teacher_tokenizer = load_teacher(
            args.teacher_base_model, None, args
        )
        if tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
            raise ValueError("OPD 对同一 token ID 打分，student/teacher 词表必须一致")
        result["ceval"] = make_torch_sampler(teacher_model, teacher_tokenizer, args, device=next(teacher_model.parameters()).device, role="teacher")
    return result


def sampling_params(tokenizer, args):
    """构造采样参数，并去重非空的结束标记。"""
    return trio.SamplingParams(
        max_tokens=args.max_tokens,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        stop=list(
            dict.fromkeys(
                token for token in (tokenizer.eos_token, "<|im_end|>") if token
            )
        ),
    )


async def collect(source, args, sampler, teacher, tokenizer, rows, params, task):
    """按阶段选择同步或异步 rollout，返回各输入的采样结果。"""
    if args.stage == "multi":
        system = (
            args.medical_system_message
            if task == "medical"
            else args.ceval_system_message
        )
        return await asyncio.gather(
            *(
                source.run_prompt_rollout_async(
                    sampler, teacher, tokenizer, row, system, args, params
                )
                for row in rows
            )
        )
    if args.stage == "medical" and args.mode == "sync":
        return [
            source.run_prompt_rollout(sampler, teacher, tokenizer, row, args, params)
            for row in rows
        ]
    return await asyncio.gather(
        *(
            source.run_prompt_rollout_async(
                sampler, teacher, tokenizer, row, args, params
            )
            for row in rows
        )
    )


def metrics(args, rows, rollouts, completed, elapsed, task, task_steps):
    """汇总 rollout 长度、反向 KL 和训练指标，多任务时按任务命名。"""
    kls = [value for rollout in rollouts for value in rollout.reverse_kls]
    lengths = [
        value for rollout in rollouts for value in rollout.completion_token_counts
    ]
    if args.stage == "multi":
        return {
            f"{task}/prompts": len(rows),
            f"{task}/datums": len(lengths),
            f"{task}/completion_tokens_mean": float(np.mean(lengths)),
            f"{task}/completion_tokens_total": sum(lengths),
            f"{task}/reverse_kl_mean": float(np.mean(kls)),
            f"{task}/reverse_kl_std": float(np.std(kls)),
            f"{task}/completion_tokens_per_second": sum(lengths) / elapsed,
            "train/step": completed,
            "train/is_medical": int(task == "medical"),
            "train/medical_steps": task_steps["medical"],
            "train/ceval_steps": task_steps["ceval"],
            "train/medical_ratio": task_steps["medical"] / completed,
            "train/ceval_ratio": task_steps["ceval"] / completed,
            "train/learning_rate": args.learning_rate,
            "time/step_elapsed_time": elapsed,
        }
    return {
        "data/prompts": len(rows),
        "data/datums": len(lengths),
        "data/completion_tokens_mean": float(np.mean(lengths)),
        "data/completion_tokens_total": sum(lengths),
        "opd/reverse_kl_mean": float(np.mean(kls)),
        "opd/reverse_kl_std": float(np.std(kls)),
        "train/step": completed,
        "train/learning_rate": args.learning_rate,
        "time/step_elapsed_time": elapsed,
        "step/completion_tokens_per_second": sum(lengths) / elapsed,
    }


def loss_metrics(args, task, objective_sum, completion_tokens, *, backend):
    """返回整轮目标之和、completion 均值与优化器实际使用的标量。"""
    prefix = f"{task}/" if args.stage == "multi" else ""
    denominator = completion_tokens if args.loss_reduction == "token_mean" else 1.0
    values = {
        f"{prefix}{backend}/objective_sum": objective_sum,
        f"{prefix}{backend}/completion_token_mean": objective_sum / completion_tokens,
        f"{prefix}{backend}/optimizer_loss": objective_sum / denominator,
    }
    if args.stage == "multi":
        # 本地任务 loss 固定记录 objective_sum，不随 loss_reduction 改变口径。
        values[f"{task}/loss"] = objective_sum
    return values


def checkpoint_log(paths, step):
    """按训练步数生成状态和采样权重的日志字段。"""
    return {
        f"save/step{step:06d}_state_path": paths["state"],
        f"save/step{step:06d}_weights_path": paths["sampler_weights"],
    }
