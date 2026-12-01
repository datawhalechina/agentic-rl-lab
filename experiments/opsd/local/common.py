"""复用 ``experiments/opsd/01-opsd-*.py`` 的题目、特权参考解答 prompt 和逐题蒸馏信号。"""

import argparse
import asyncio

import numpy as np
import pytrio as trio

from local.distillation_ops import source_args
from local.upstream import load_module


def arguments(argv=None):
    """按同步或异步模式加载原脚本并解析参数。"""
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--mode", choices=("sync", "async"), default="async")
    selected, rest = selector.parse_known_args(argv)
    source = load_module("opsd", f"01-opsd-{selected.mode}.py")
    args = source_args(source, "opsd", rest, teacher=False)
    targets = [name.strip() for name in args.target_modules.split(",") if name.strip()]
    if args.train_unembed and "lm_head" not in targets:
        targets.append("lm_head")
    if not targets:
        raise ValueError("--target-modules 必须包含至少一个可训练模块")
    args.target_modules = ",".join(targets)
    args.mode = selected.mode
    return source, args


def sampling_params(tokenizer, args):
    """根据训练参数构造采样配置，并去重非空结束标记。"""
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


async def collect(source, sampler, teacher, tokenizer, rows, args, params):
    """按模式逐条同步采样，或限制并发地异步采样。"""
    if args.mode == "sync":
        return [
            source.run_prompt_rollout(sampler, teacher, tokenizer, row, args, params)
            for row in rows
        ]
    semaphore = asyncio.Semaphore(args.max_concurrency)
    return await asyncio.gather(
        *(
            source.run_prompt_rollout_async(
                sampler, teacher, tokenizer, row, args, params, semaphore
            )
            for row in rows
        )
    )


def metrics(args, rows, rollouts, step, elapsed):
    """汇总 rollout 统计，并按配置间隔附带一条学生回答。"""
    kls = [value for rollout in rollouts for value in rollout.reverse_kls]
    lengths = [
        value for rollout in rollouts for value in rollout.completion_token_counts
    ]
    student = [value for rollout in rollouts for value in rollout.student_logprobs]
    teacher = [value for rollout in rollouts for value in rollout.teacher_logprobs]
    result = {
        "train/step": step,
        "train/learning_rate": args.learning_rate,
        "data/prompts": len(rows),
        "data/datums": len(lengths),
        "data/completion_tokens_mean": float(np.mean(lengths)),
        "data/completion_tokens_total": sum(lengths),
        "opd/reverse_kl_mean": float(np.mean(kls)),
        "opd/reverse_kl_std": float(np.std(kls)),
        "opd/advantage_mean": float(-args.kl_penalty_coef * np.mean(kls)),
        "opd/student_logprob_mean": float(np.mean(student)),
        "opd/teacher_logprob_mean": float(np.mean(teacher)),
        "time/step_elapsed_time": elapsed,
    }
    if args.log_sample_every_steps > 0 and step % args.log_sample_every_steps == 0:
        sample = next(
            (rollout.sample_text for rollout in rollouts if rollout.sample_text), None
        )
        if sample is not None:
            result["sample/student_completion"] = sample
    return result


def checkpoint_log(paths, step):
    """返回 checkpoint 步数和状态、采样权重路径。"""
    return {
        "checkpoint/step": step,
        "checkpoint/state_path": paths["state"],
        "checkpoint/sampler_weights_path": paths["sampler_weights"],
    }
