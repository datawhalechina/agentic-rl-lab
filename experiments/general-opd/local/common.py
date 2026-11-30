"""准备 DeepMath 采样参数，采集学生回答和教师评分并汇总指标。"""

import argparse
import asyncio

import numpy as np
import pytrio as trio

from local.distillation_ops import source_args
from local.upstream import load_module

TEACHER_BASE_MODEL = "Qwen/Qwen3.8-27B"


def arguments(argv=None):
    """解析同步或异步模式，返回对应原脚本及训练参数。"""
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--mode", choices=("sync", "async"), default="sync")
    selected, rest = selector.parse_known_args(argv)
    name = "01-demo-sync.py" if selected.mode == "sync" else "02-demo-async.py"
    source = load_module("general-opd", name)
    args = source_args(source, "general-opd", rest)
    args.mode = selected.mode
    if not any(
        token == "--teacher-base-model" or token.startswith("--teacher-base-model=")
        for token in rest
    ):
        args.teacher_base_model = TEACHER_BASE_MODEL
    return source, args


def sampling_params(tokenizer, args):
    """根据训练参数和 tokenizer 的结束标记构造采样参数。"""
    return trio.SamplingParams(
        max_tokens=args.max_tokens,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        stop=[token for token in (tokenizer.eos_token, "<|im_end|>") if token],
    )


async def collect(source, sampler, teacher, tokenizer, rows, args, params):
    """返回训练 Datum、逐 token 的反向 KL 估计和各回答长度。

    反向 KL 用采样时记录的学生对数概率减去教师对同一 token 的对数概率。
    """
    if args.mode == "async":
        results = await asyncio.gather(
            *(
                source.run_prompt_rollout(
                    sampler, teacher, tokenizer, row, args, params
                )
                for row in rows
            )
        )
        return tuple(
            [item for result in results for item in result[index]] for index in range(3)
        )

    datums, reverse_kls, lengths = [], [], []
    for row in rows:
        prompt = source.build_prompt(
            tokenizer, row["question"], args.question_suffix, args.enable_thinking
        )
        sampled = sampler.sample(
            prompt=trio.ModelInput.from_ints(prompt),
            num_samples=args.group_size,
            sampling_params=params,
            return_text=False,
        ).result()
        for sequence in sampled.sequences:
            if not sequence.tokens:
                continue
            old = list(sequence.logprobs)
            teacher_logprobs = source.completion_teacher_logprobs(
                teacher, prompt, sequence.tokens
            )
            reverse_kl = np.asarray(old) - np.asarray(teacher_logprobs)
            datums.append(
                source.build_opd_datum(
                    prompt, sequence.tokens, old, -args.kl_penalty_coef * reverse_kl
                )
            )
            reverse_kls.extend(reverse_kl.tolist())
            lengths.append(len(sequence.tokens))
    return datums, reverse_kls, lengths


def metrics(args, datums, reverse_kls, lengths, elapsed):
    """汇总样本数、回答长度、反向 KL 和训练耗时指标。"""
    return {
        "data/datums": len(datums),
        "data/completion_tokens_mean": float(np.mean(lengths)),
        "data/completion_tokens_total": sum(lengths),
        "data/completion_tokens_per_second": sum(lengths) / elapsed,
        "opd/reverse_kl_mean": float(np.mean(reverse_kls)),
        "opd/reverse_kl_std": float(np.std(reverse_kls)),
        "train/learning_rate": args.learning_rate,
        "time/step_elapsed_time": elapsed,
    }
