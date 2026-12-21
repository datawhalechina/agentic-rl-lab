"""使用 PyTRIO 对 Qwen3.5-4B 做 ToolRL（单步工具调用 + 细粒度规则奖励的 GRPO）。

与官方实现的对应关系：
- 数据：rlla_4k（prepare_data.py），每条样本只生成"下一步"回复，不执行工具。
- 奖励：reward.py，R = R_format[0,1] + R_correct[-3,3]。
- advantage：组内 (r - mean) / (std + eps)，std 为总体标准差（与论文公式一致）。
- 不加 KL（官方 run_grpo.sh 中 use_kl_loss=False）。
- loss：PyTRIO 内置 ppo（clip ε=0.2，对应 verl 默认值）。
与官方不同：LoRA 而非全参数微调（因此学习率更大），每步题数远小于官方的 512。

小规模验证（先确认格式、奖励和花费）:
uv run python experiments/toolrl/train.py \
    --max-steps 20 \
    --questions-per-batch 32 \
    --group-size 4 \
    --save-every 10 \
    --swanlab-mode online \
    --run-name toolrl-qwen35-4b-step20

本地快速冒烟（不上传 SwanLab）:
uv run python experiments/toolrl/train.py \
    --max-steps 2 \
    --questions-per-batch 4 \
    --group-size 4 \
    --save-every 0 \
    --swanlab-mode disabled
"""

import argparse
import asyncio
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pytrio as trio
import swanlab
from tqdm import tqdm

from data import ToolExample, shuffled_examples, take_batch
from protocol import build_prompt, completion_to_response, stop_sequences
from reward import RewardConfig, RewardResult, score_response


MAX_MICRO_BATCH_ITEMS = 32  # 单个 micro-batch 最多容纳的 Datum 数。
MAX_MICRO_BATCH_PADDED_TOKENS = 64_000  # 单批 padding 矩形允许的最大 token 数。
ADVANTAGE_EPS = 1e-6  # advantage 标准化分母里的 η。

# PPO-clip 阈值（ratio 的绝对上下界）：verl 默认 ε=0.2，对应 [0.8, 1.2]。
PPO_LOSS_CONFIG = {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2}


@dataclass
class Sample:
    """保存一条 completion 及其训练信号。"""

    question_index: int  # 在当前 batch 中属于第几道题。
    prompt_tokens: list[int]  # 生成前的完整输入 token。
    tokens: list[int]  # 生成的 completion token。
    logprobs: list[float]  # 采样时旧策略的 logprob。
    text: str  # completion 文本。
    stop_reason: str  # PyTRIO 返回的终止原因。
    result: RewardResult  # 奖励及分项。
    advantage: float = 0.0  # 组内标准化后的 advantage。


@dataclass
class TrainingDatum:
    """把 PyTRIO Datum 和真实 token 数放在一起，供装箱使用。"""

    datum: trio.Datum
    num_tokens: int


# ---------------------------------------------------------------------------
# 数据与 rollout
# ---------------------------------------------------------------------------


def filter_by_prompt_length(
    examples: list[ToolExample],
    tokenizer: Any,
    max_prompt_tokens: int,
    think_prefill: bool = False,
) -> tuple[list[ToolExample], list[list[int]]]:
    """丢弃 prompt 超过上限的样本（官方 max_prompt_length=2048），同时缓存 prompt token。"""
    kept: list[ToolExample] = []
    prompts: list[list[int]] = []
    for example in tqdm(examples, desc="Tokenizing prompts", unit="example"):
        tokens = build_prompt(tokenizer, example.instruction, example.input, think_prefill)
        if len(tokens) <= max_prompt_tokens:
            kept.append(example)
            prompts.append(tokens)
    return kept, prompts


def read_sequence(
    sequence: Any, tokenizer: Any, think_prefill: bool = False
) -> tuple[list[int], list[float], str, str]:
    """读取采样序列并校验 token 与 logprob 对齐。"""
    tokens = [int(token) for token in sequence.tokens]
    logprobs = [float(value) for value in sequence.logprobs]
    if len(tokens) != len(logprobs):
        raise ValueError(f"采样 token 与 logprob 长度不一致: {len(tokens)} != {len(logprobs)}")
    text = sequence.text
    if text is None:
        text = tokenizer.decode(tokens, skip_special_tokens=False)
    return tokens, logprobs, completion_to_response(text, tokenizer, think_prefill), str(getattr(sequence, "stop_reason", ""))


async def sample_batch_async(
    sampling_client: Any,
    prompts: list[list[int]],
    params: trio.SamplingParams,
    group_size: int,
) -> list[Any]:
    """并发提交整批题目的采样请求，每题一次采 group_size 条。"""
    tasks = [
        sampling_client.sample_async(
            prompt=trio.ModelInput.from_ints(prompt),
            num_samples=group_size,
            sampling_params=params,
            return_text=True,
        )
        for prompt in prompts
    ]
    return list(await asyncio.gather(*tasks))


def compute_group_advantages(samples: list[Sample], normalize_std: bool) -> None:
    """按题分组计算 GRPO advantage；组内 reward 全相同时 advantage 为 0。"""
    groups: dict[int, list[Sample]] = defaultdict(list)
    for sample in samples:
        groups[sample.question_index].append(sample)
    for group in groups.values():
        rewards = np.asarray([sample.result.reward for sample in group], dtype=np.float64)
        centered = rewards - rewards.mean()
        if normalize_std:
            centered = centered / (rewards.std() + ADVANTAGE_EPS)
        for sample, advantage in zip(group, centered, strict=True):
            sample.advantage = float(advantage)


def rollout_batch(
    sampling_client: Any,
    tokenizer: Any,
    batch: list[ToolExample],
    prompts: list[list[int]],
    params: trio.SamplingParams,
    args: argparse.Namespace,
    reward_config: RewardConfig,
) -> list[Sample]:
    """为一批题目采样、打分并计算 advantage。"""
    responses = asyncio.run(sample_batch_async(sampling_client, prompts, params, args.group_size))
    samples: list[Sample] = []
    for question_index, (example, prompt, response) in enumerate(zip(batch, prompts, responses, strict=True)):
        if len(response.sequences) != args.group_size:
            raise RuntimeError(f"请求 {args.group_size} 条 completion，实际返回 {len(response.sequences)} 条")
        for sequence in response.sequences:
            tokens, logprobs, text, stop_reason = read_sequence(sequence, tokenizer, think_prefill=args.think_prefill)
            samples.append(
                Sample(
                    question_index=question_index,
                    prompt_tokens=prompt,
                    tokens=tokens,
                    logprobs=logprobs,
                    text=text,
                    stop_reason=stop_reason,
                    result=score_response(text, example.ground_truth, reward_config),
                )
            )
    compute_group_advantages(samples, normalize_std=not args.no_std_norm)
    return samples


def write_rollouts(path: Path, step: int, batch: list[ToolExample], samples: list[Sample]) -> None:
    """把本步全部采样追加写入 JSONL，便于事后逐条查看模型行为的变化。"""
    group_size = len(samples) // len(batch)  # rollout_batch 按题连续追加，每题 group_size 条
    with path.open("a", encoding="utf-8") as file:
        for index, sample in enumerate(samples):
            example = batch[sample.question_index]
            record = {
                "step": step,
                "example_id": example.id,
                "question_index": sample.question_index,
                "sample_index": index % group_size,
                "has_tool_call": example.has_tool_call,
                "text": sample.text,
                "ground_truth": example.ground_truth,
                "reward": sample.result.reward,
                "format_reward": sample.result.format_reward,
                "correct_reward": sample.result.correct_reward,
                "exact_match": sample.result.exact_match,
                "advantage": sample.advantage,
                "stop_reason": sample.stop_reason,
                "num_tokens": len(sample.tokens),
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 训练 Datum 与 micro-batch
# ---------------------------------------------------------------------------


def build_datum(sample: Sample) -> TrainingDatum:
    """把一条 completion 转成 PyTRIO ppo loss 所需的 Datum（prompt 位置不计 loss）。"""
    if not sample.tokens:
        raise ValueError("Cannot train on an empty completion")
    observation_len = len(sample.prompt_tokens) - 1
    input_tokens = sample.prompt_tokens + sample.tokens[:-1]
    target_tokens = [0] * observation_len + sample.tokens
    logprobs = [0.0] * observation_len + sample.logprobs
    advantages = [0.0] * observation_len + [sample.advantage] * len(sample.tokens)
    if not len(input_tokens) == len(target_tokens) == len(logprobs) == len(advantages):
        raise ValueError("Datum 的 input、target、logprobs 和 advantages 长度不一致")
    datum = trio.Datum(
        model_input=trio.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={
            "target_tokens": np.asarray(target_tokens, dtype=np.int64),
            "logprobs": np.asarray(logprobs, dtype=np.float32),
            "advantages": np.asarray(advantages, dtype=np.float32),
        },
    )
    return TrainingDatum(datum=datum, num_tokens=len(input_tokens))


def pack_micro_batches(datums: list[TrainingDatum]) -> list[list[TrainingDatum]]:
    """按 padding 后的矩形面积用 first-fit decreasing 装箱（同 retool/train.py）。"""
    batches: list[list[TrainingDatum]] = []
    batch_max_tokens: list[int] = []
    for item in sorted(datums, key=lambda datum: datum.num_tokens, reverse=True):
        for index, batch in enumerate(batches):
            next_items = len(batch) + 1
            next_max_tokens = max(batch_max_tokens[index], item.num_tokens)
            if next_items <= MAX_MICRO_BATCH_ITEMS and next_items * next_max_tokens <= MAX_MICRO_BATCH_PADDED_TOKENS:
                batch.append(item)
                batch_max_tokens[index] = next_max_tokens
                break
        else:
            batches.append([item])
            batch_max_tokens.append(item.num_tokens)
    return batches


def weight_micro_batch_for_global_mean(micro_batch: list[TrainingDatum], total_samples: int) -> list[trio.Datum]:
    """把第 k 个 micro-batch 的 advantage 乘以 n_k / N，使梯度累积等价于全局样本均值。"""
    weight = np.float32(len(micro_batch) / total_samples)
    weighted: list[trio.Datum] = []
    for item in micro_batch:
        inputs = item.datum.loss_fn_inputs
        weighted.append(
            trio.Datum(
                model_input=item.datum.model_input,
                loss_fn_inputs={
                    "target_tokens": inputs["target_tokens"].to_numpy(),
                    "logprobs": inputs["logprobs"].to_numpy(),
                    "advantages": inputs["advantages"].to_numpy() * weight,
                },
            )
        )
    return weighted


# ---------------------------------------------------------------------------
# 指标与 checkpoint
# ---------------------------------------------------------------------------


def mean(values: list[float]) -> float:
    """计算列表均值，空列表返回零。"""
    return sum(values) / len(values) if values else 0.0


def rollout_metrics(samples: list[Sample], args: argparse.Namespace, reward_config: RewardConfig) -> dict[str, float]:
    """汇总奖励分项、生成长度和退化组比例。"""
    groups: dict[int, list[float]] = defaultdict(list)
    for sample in samples:
        groups[sample.question_index].append(sample.advantage)
    truncated = [
        sample.stop_reason == "length" or len(sample.tokens) >= args.max_tokens for sample in samples
    ]
    return {
        "reward/mean": mean([s.result.reward for s in samples]),
        "reward/format": mean([s.result.format_reward for s in samples]),
        "reward/correct": mean([s.result.correct_reward for s in samples]),
        "reward/format_pass_rate": mean([float(s.result.format_reward == reward_config.format_max) for s in samples]),
        "reward/exact_match": mean([float(s.result.exact_match) for s in samples]),
        "rollout/gen_len": mean([float(len(s.tokens)) for s in samples]),
        "rollout/truncated_rate": mean([float(flag) for flag in truncated]),
        "train/degenerate_group_rate": mean(
            [float(all(advantage == 0.0 for advantage in values)) for values in groups.values()]
        ),
    }


def merge_trainer_metrics(results: list[Any]) -> dict[str, float]:
    """合并多个 micro-batch 的远端指标；预加权后的 mean loss 需要求和。"""
    values: dict[str, list[float]] = defaultdict(list)
    for result in results:
        for key, value in dict(result.metrics).items():
            if isinstance(value, (int, float, np.number)):
                values[key].append(float(value))
    return {
        f"trainer/{key}": sum(items) if key in {"loss_mean", "loss/mean"} else mean(items)
        for key, items in values.items()
    }


def save_checkpoint(training_client: Any, name: str) -> None:
    """同时保存断点 state（续训用）和 sampler weights（eval 用）。"""
    state = training_client.save_state(name=f"{name}-state").result()
    weights = training_client.save_weights_for_sampler(name=f"{name}-weights").result()
    print(f"Saved state: {state.path}")
    print(f"Saved sampler weights: {weights.path}")


def print_debug_sample(tokenizer: Any, samples: list[Sample]) -> None:
    """第一步打印 prompt 末尾和一条采样，用来确认 prompt 结尾（默认停在 assistant 行，--think-prefill 时以 <think> 结尾）和回复格式符合预期。"""
    sample = samples[0]
    prompt_tail = tokenizer.decode(sample.prompt_tokens[-40:], skip_special_tokens=False)
    tqdm.write("=" * 30 + " prompt 末尾（含特殊符号）" + "=" * 30)
    tqdm.write(prompt_tail)
    tqdm.write("=" * 30 + " 第一条采样 " + "=" * 30)
    tqdm.write(sample.text)
    tqdm.write(f"stop_reason={sample.stop_reason!r} reward={sample.result}")
    tqdm.write("=" * 72)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """解析训练超参数。"""
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=base_dir / "datasets" / "train.jsonl")
    parser.add_argument("--max-train-samples", type=int, default=0, help="只用前 N 条训练数据；0 表示全部")
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--questions-per-batch", type=int, default=32, help="每步题数（官方 512）")
    parser.add_argument("--group-size", type=int, default=4, help="每题采样数（官方 4）")
    parser.add_argument("--max-prompt-tokens", type=int, default=2048, help="超过此长度的 prompt 直接丢弃（官方 2048）")
    parser.add_argument("--max-tokens", type=int, default=1024, help="每条 completion 最多生成 token 数（官方 1024）")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=4e-5, help="LoRA 学习率（官方全参数为 1e-6）")
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument(
        "--granularity",
        choices=["fine", "intermediate", "coarse", "strict"],
        default="fine",
        help="正确性奖励粒度（论文 Table 5 的消融）",
    )
    parser.add_argument("--correct-max", type=float, default=3.0, help="正确性奖励上限；1.0 对应论文 Equal Max 消融")
    parser.add_argument("--no-std-norm", action="store_true", help="advantage 只减均值、不除标准差")
    parser.add_argument(
        "--strict-think-newline",
        action="store_true",
        help="不把 </think> 后的双换行归一成单换行（与官方格式检查完全一致）",
    )
    parser.add_argument(
        "--think-prefill",
        action="store_true",
        help="在 prompt 末尾预填 <think>（开启 thinking 渲染），模型直接续写思考内容；默认不预填，与官方一致",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--save-rollouts",
        action="store_true",
        help="把每步全部采样文本和奖励写入 rollouts/<run-name>.jsonl",
    )
    parser.add_argument("--save-every", type=int, default=10, help="每隔多少步保存 checkpoint；0 表示只在结束时保存")
    parser.add_argument("--run-name", default="toolrl-qwen35-4b")
    parser.add_argument("--swanlab-project", default="agentic-rl-lab-toolrl")
    parser.add_argument("--swanlab-mode", choices=["online", "offline", "local", "disabled"], default="online")
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """同步训练循环；每步的整批采样用 asyncio 并发提交。"""
    examples = shuffled_examples(args.data, args.seed)
    if args.max_train_samples > 0:
        examples = examples[: args.max_train_samples]
    if not examples:
        raise ValueError("训练数据为空，请先运行 prepare_data.py")

    service_client = trio.ServiceClient(
        display_name=args.swanlab_project,
        description="ToolRL 训练会话：单步工具调用与细粒度规则奖励 GRPO。",
    )
    training_client = service_client.create_lora_training_client(
        base_model=args.base_model,
        rank=args.lora_rank,
        seed=args.seed,
        display_name=f"{args.swanlab_project}-train",
        description="在单步工具调用任务上使用细粒度规则奖励与 GRPO 训练 LoRA 模型。",
    )
    tokenizer = training_client.get_tokenizer()

    examples, prompts = filter_by_prompt_length(
        examples, tokenizer, args.max_prompt_tokens, think_prefill=args.think_prefill
    )
    print(f"可用训练样本 {len(examples)} 条（prompt ≤ {args.max_prompt_tokens} tokens）")
    if not examples:
        raise ValueError("过滤后没有可用样本，请调大 --max-prompt-tokens")

    reward_config = RewardConfig(
        granularity=args.granularity,
        correct_max=args.correct_max,
        normalize_think_newline=not args.strict_think_newline,
    )
    sampling_params = trio.SamplingParams(
        max_tokens=args.max_tokens,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        stop=stop_sequences(tokenizer),
    )
    adam_params = trio.AdamParams(learning_rate=args.learning_rate, beta1=args.beta1, beta2=args.beta2)
    run = swanlab.init(
        project=args.swanlab_project,
        name=args.run_name,
        mode=args.swanlab_mode,
        config={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    )

    rollout_path: Path | None = None
    if args.save_rollouts:
        rollout_path = Path(__file__).resolve().parent / "rollouts" / f"{args.run_name}.jsonl"
        rollout_path.parent.mkdir(parents=True, exist_ok=True)
        rollout_path.write_text("", encoding="utf-8")  # 同名 run 重跑时覆盖旧文件
        print(f"Rollouts will be saved to {rollout_path}")

    try:
        for step in tqdm(range(args.max_steps), desc="Training", unit="step"):
            step_started = perf_counter()
            start = step * args.questions_per_batch
            batch = take_batch(examples, start, args.questions_per_batch)
            batch_prompts = [prompts[(start + offset) % len(prompts)] for offset in range(len(batch))]

            # 每步先导出当前 LoRA 权重，保证 rollout 来自当前策略（on-policy）。
            sampling_client = training_client.save_weights_and_get_sampling_client()
            rollout_started = perf_counter()
            samples = rollout_batch(
                sampling_client, tokenizer, batch, batch_prompts, sampling_params, args, reward_config
            )
            rollout_seconds = perf_counter() - rollout_started
            if step == 0:
                print_debug_sample(tokenizer, samples)
            if rollout_path is not None:
                write_rollouts(rollout_path, step, batch, samples)

            # advantage 为 0 的样本不产生梯度，不必上传；但全局均值的分母仍是全部样本数。
            datums = [build_datum(sample) for sample in samples if sample.advantage != 0.0]
            micro_batches = pack_micro_batches(datums)
            trainer_results = [
                training_client.forward_backward(
                    weight_micro_batch_for_global_mean(micro_batch, total_samples=len(samples)),
                    loss_fn="ppo",
                    loss_fn_config=PPO_LOSS_CONFIG,
                ).result()
                for micro_batch in micro_batches
            ]
            if micro_batches:
                training_client.optim_step(adam_params).result()

            metrics = rollout_metrics(samples, args, reward_config)
            metrics.update(merge_trainer_metrics(trainer_results))
            loss_mean = metrics.get("trainer/loss_mean", metrics.get("trainer/loss/mean"))
            metrics["train/num_datums"] = float(len(datums))
            metrics["train/micro_batches"] = float(len(micro_batches))
            metrics["train/tokens"] = float(sum(item.num_tokens for item in datums))
            metrics["train/update_skipped"] = float(not micro_batches)

            if args.save_every > 0 and (step + 1) % args.save_every == 0:
                save_checkpoint(training_client, f"{args.run_name}-step-{step + 1}")

            metrics["time/rollout_seconds"] = rollout_seconds
            metrics["time/step_seconds"] = perf_counter() - step_started
            swanlab.log(metrics, step=step)
            loss_text = "skipped" if not micro_batches else ("missing" if loss_mean is None else f"{loss_mean:.4f}")
            tqdm.write(
                f"step={step + 1}/{args.max_steps} "
                f"time={metrics['time/step_seconds']:.1f}s "
                f"loss={loss_text} datums={len(datums)} "
                f"reward={metrics['reward/mean']:.3f} "
                f"format={metrics['reward/format_pass_rate']:.3f} "
                f"correct={metrics['reward/correct']:.3f} "
                f"exact={metrics['reward/exact_match']:.3f} "
                f"degenerate={metrics['train/degenerate_group_rate']:.2f}"
            )

        # 最后一步若已按 save_every 保存过，就不再重复保存一份 final。
        if args.save_every <= 0 or args.max_steps % args.save_every != 0:
            save_checkpoint(training_client, f"{args.run_name}-final")
    finally:
        run.finish()


if __name__ == "__main__":
    main(parse_args())
