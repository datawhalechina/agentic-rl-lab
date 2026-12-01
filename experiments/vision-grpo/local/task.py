"""GeoQA 图文提示、选项奖励、组内采样与训练样本构造。"""

import asyncio

from local.upstream import load_module

official = load_module("vision-grpo", "train.py")


async def collect(args, sampler, tokenizer, image_processor, train_data, step):
    """并发采样本轮题组，返回 (datums, metrics)。

    奖励和格式统计包含退化组；训练 datums 排除退化组和空回答。
    """
    rows = list(official.pick_batch(train_data, step, args.batch_size))
    params = official.trio.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        stop="<|im_end|>",
    )
    async def run_group(group_index, row):
        """为单道图文题采样一组回答并计算奖励。"""
        return await official.run_rollout_group(
            sampler,
            tokenizer,
            official.build_prompt_chunks(
                tokenizer,
                image_processor,
                row["image"],
                str(row["subject"]),
                [str(choice) for choice in row["choices"]],
            ),
            official.CHOICE_LETTERS[int(row["label"])],
            params,
            args.group_size,
        )

    groups = await asyncio.gather(
        *(run_group(group_index, row) for group_index, row in enumerate(rows))
    )
    datums, samples, rewards = [], [], []
    degenerate = 0
    for row, group in zip(rows, groups, strict=True):
        samples.extend(group.samples)
        group_rewards = [sample.reward for sample in group.samples]
        rewards.append(sum(group_rewards) / len(group_rewards))
        if args.show_samples:
            print(
                f"GeoQA id={row['id']} gold={official.CHOICE_LETTERS[int(row['label'])]}"
            )
            for index, sample in enumerate(group.samples):
                print(
                    f"  sample={index} predicted={sample.predicted_choice} "
                    f"reward={sample.reward:.0f} text={sample.text!r}"
                )
        if len(set(group_rewards)) == 1:
            degenerate += 1
            continue
        datums.extend(
            official.build_grpo_datum(group, sample)
            for sample in group.samples
            if sample.tokens
        )
    return datums, {
        "reward": sum(rewards) / len(rewards),
        "format_rate": sum(sample.predicted_choice is not None for sample in samples)
        / len(samples),
        "degenerate_fraction": degenerate / len(groups),
        "train_datums": len(datums),
        "rollout/completion_tokens_mean": sum(len(sample.tokens) for sample in samples)
        / len(samples),
    }
