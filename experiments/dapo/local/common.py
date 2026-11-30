"""本章共用的数据、补采样、奖励和统计函数；定义取自 ``experiments/dapo/train.py``。"""

import asyncio
from dataclasses import asdict
import json
from pathlib import Path

import torch

from local.upstream import load_module, parse_original_args, UPSTREAM_COMMIT
from local.sampling import add_generation_batch_args, bind_generation_batch
from local.torch_runtime import aligned_token_logprobs


def source():
    """加载并返回上游 DAPO 训练模块。"""
    return load_module("dapo", "train.py")


def parse_args(argv=None, *, backend="torch"):
    """解析上游及本地选项，校验正值参数并绑定生成批次配置。"""
    def local_options(parser):
        """向解析器添加本地运行和生成批次选项。"""
        parser.add_argument("--device", default="cuda:0")
        parser.add_argument("--revision", default=None)
        parser.add_argument(
            "--dtype", choices=("bfloat16", "float32"), default="bfloat16"
        )
        parser.add_argument("--lora-alpha", type=int, default=None)
        parser.add_argument(
            "--target-modules",
            default=(
                "q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,"
                "out_proj,gate_proj,up_proj,down_proj"
            ),
        )
        parser.add_argument("--microbatch-size", type=int, default=1)
        parser.add_argument("--logprob-chunk-size", type=int, default=64)
        parser.add_argument("--adam-eps", type=float, default=1e-12)
        parser.add_argument("--weight-decay", type=float, default=0.0)
        parser.add_argument(
            "--output-dir", type=Path, default=Path("outputs") / f"dapo-{backend}"
        )
        parser.add_argument("--swanlab-logdir", type=Path, default=None)
        parser.add_argument("--optimizer-offload", action="store_true")
        add_generation_batch_args(parser)

    args = parse_original_args(source(), local_options, argv)
    args.chapter = "dapo"
    args.lora_alpha = args.lora_rank if args.lora_alpha is None else args.lora_alpha
    if min(args.microbatch_size, args.logprob_chunk_size, args.lora_alpha) < 1:
        raise ValueError("microbatch-size、logprob-chunk-size 和 lora-alpha 必须为正")
    return bind_generation_batch(args, "dapo")


def make_cursor(args):
    """按种子打乱并可选截断数据，返回样本游标和样本数。"""
    chapter = source()
    examples = chapter.shuffled_examples(args.data, args.seed)
    if args.max_train_samples:
        examples = examples[: args.max_train_samples]
    return chapter.ExampleCursor(examples), len(examples)


def collect(sampler, tokenizer, cursor, args, step):
    """按 ``experiments/dapo/rollout.py`` 的 ``collect_rollout_batch`` 采样一轮，返回 rollout batch 和训练 Datum。"""
    chapter = source()
    preset = chapter.preset_for(args.algorithm)
    candidate_limit = args.groups_per_step * (
        args.max_candidate_multiplier if preset.dynamic_sampling else 1
    )
    config = chapter.RolloutConfig(
        group_size=args.group_size,
        max_prompt_tokens=args.max_prompt_tokens,
        max_tokens=args.max_tokens,
        overlong_cache=args.overlong_cache,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        concurrency=args.rollout_concurrency,
        seed=args.seed + step * candidate_limit,
    )
    sampler.task_id = f"local-step-{step}"
    batch = asyncio.run(
        chapter.collect_rollout_batch(
            sampler,
            tokenizer,
            cursor.take,
            algorithm=args.algorithm,
            requested_groups=args.groups_per_step,
            config=config,
            max_candidate_groups=candidate_limit,
        )
    )
    return batch, chapter.build_training_datums(batch.train_groups)


def write_config(args, dataset_size, backend, *, lora_target_names=None):
    """创建输出目录，写入运行配置并返回配置字典；目录不能已存在。"""
    config = {
        **source().serializable_config(args),
        "execution_backend": backend,
        "upstream_commit": UPSTREAM_COMMIT,
        "dataset_size": dataset_size,
        "preset": asdict(source().preset_for(args.algorithm)),
        "pytrio_version": source().package_version("pytrio"),
        "swanlab_version": source().package_version("swanlab"),
        "tracking_tags": [args.algorithm.upper(), "DAPO-Math-17K"],
    }
    if lora_target_names is not None:
        config["lora_target_names"] = list(lora_target_names)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return config


def datum_logprobs(model, item, chunk_size):
    """返回与输入等长的 logprob 向量，completion 位置有值，其余位置为 0。"""
    datum = item.datum
    inputs = datum.model_input.to_ints()
    targets = datum.loss_fn_inputs["target_tokens"].data
    positions = [
        index for index, selected in enumerate(item.completion_mask) if selected
    ]
    values = aligned_token_logprobs(
        model, inputs, targets, positions=positions, chunk_size=chunk_size
    )
    full = torch.zeros(len(inputs), device=values.device, dtype=values.dtype)
    return full.index_copy(0, torch.tensor(positions, device=values.device), values)


def diagnostics(model, items, preset, chunk_size):
    """用 ``experiments/dapo/train.py`` 的 ``make_ppo_loss_fn`` callback 统计整轮指标。"""
    if not items:
        return {}
    with torch.no_grad():
        values = [datum_logprobs(model, item, chunk_size).cpu() for item in items]
        _, metrics = source().make_ppo_loss_fn(items, preset)(
            [item.forward_datum() for item in items], values
        )
    return metrics
