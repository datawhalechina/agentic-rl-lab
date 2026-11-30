# 把原生 verl 张量转换为本章监控量，沿用框架的 SwanLab logger。

from collections import defaultdict
from importlib import import_module

from local.types import Sample
from local.verl_runtime import materialize_non_tensor_field


def policy_statistics(chapter, current, old, advantages, mask, config):
    """固定大小的物理批先累加分子，再交给原生 MEAN 聚合恢复全批和。"""
    mask = mask.bool()
    micro_size = current.shape[0]
    info = config.global_batch_info
    total, dp = int(info["global_batch_size"]), int(info["dp_size"])
    if config.use_dynamic_bsz or micro_size != config.ppo_micro_batch_size_per_gpu:
        raise ValueError("诊断量使用固定大小的 ppo_micro_batch_size_per_gpu")
    if total % (dp * micro_size):
        raise ValueError("完整回答数必须能被 DP 卡数 × 每卡 microbatch 整除")
    samples, values = [], []
    for index, selected in enumerate(mask):
        count = int(selected.sum())
        if count == 0:
            raise ValueError("每条 completion 至少需要一个有效 token")
        advantage = advantages[index, selected].detach()
        if not bool((advantage == advantage[0]).all()):
            raise ValueError("本章的单轮回答使用同一个 sequence advantage")
        samples.append(
            Sample(
                str(index),
                [0],
                [0] * count,
                old[index, selected].detach(),
                reward=0.0,
                advantage=float(advantage[0]),
            )
        )
        values.append(current[index, selected])
    chapter_metrics = import_module(f"experiments.{chapter}.local.metrics")
    stats = chapter_metrics.loss_statistics(
        values,
        samples,
        clip_low=config.clip_ratio_low,
        clip_high=config.clip_ratio_high,
    )
    return {
        f"tutorial_stats/{key}": value * total / micro_size
        for key, value in stats.items()
    }


def groups_from_batch(data, tokenizer):
    """将批数据按 uid 分组成 Sample 列表。

    response_mask 仅保留有效回答 token。填充过的提示可用 prompt_attention_mask 去除填充。
    """
    groups = defaultdict(list)
    uids = materialize_non_tensor_field(data["uid"], field="uid")
    extras = materialize_non_tensor_field(data["extra_fields"], field="extra_fields")
    for index, uid in enumerate(uids):
        mask = data["response_mask"][index].bool()
        tokens = data["responses"][index][mask].tolist()
        if not tokens:
            raise ValueError("监控需要非空 completion")
        advantage = data["advantages"][index][mask]
        details = extras[index].get("reward_extra_info", {})
        prompt = data["prompts"][index]
        prompt_masks = data.get("prompt_attention_mask")
        if prompt_masks is not None:
            prompt = prompt[prompt_masks[index].bool()]
        sample = Sample(
            str(uid),
            prompt.tolist(),
            tokens,
            data["rollout_log_probs"][index][mask].detach().cpu().tolist(),
            reward=float(data["rm_scores"][index].sum()),
            advantage=float(advantage[0]),
            text=tokenizer.decode(tokens, skip_special_tokens=False),
            base_reward=details.get("base_reward"),
            correct=details.get("correct"),
            valid_format=details.get("valid_format"),
        )
        groups[str(uid)].append(sample)
    return list(groups.values())


def chapter_metrics(
    chapter, groups, native_metrics, config, *, global_step, step_seconds
):
    """返回章节指标。若有原生策略损失，另将其记录为 backend/verl/policy_loss。"""
    module = import_module(f"experiments.{chapter}.local.metrics")
    samples = [sample for group in groups for sample in group]
    active = [sample for sample in samples if sample.advantage != 0.0]
    result = module.rollout_metrics(
        groups, data_cursor_consumed=global_step * config.data.train_batch_size
    )
    result.update(
        {
            "tutorial/step": global_step - 1,
            "train/update_skipped": float(not active),
            "train/learning_rate": config.actor_rollout_ref.actor.optim.lr,
            "time/step_seconds": float(step_seconds),
        }
    )
    actor = config.actor_rollout_ref.actor
    prefix = "actor/tutorial_stats/"
    stats = {
        key[len(prefix) :]: float(value)
        for key, value in native_metrics.items()
        if key.startswith(prefix)
    }
    if stats and active:
        if chapter == "gspo":
            result.update(
                module.loss_metrics(
                    stats,
                    normalization_sequences=len(samples),
                    normalization_tokens=sum(len(s.completion_tokens) for s in samples),
                )
            )
        elif actor.policy_loss.loss_mode == "tutorial_grpo_cispo":
            stats["datum_tokens"] = sum(
                len(s.prompt_tokens) - 1 + len(s.completion_tokens) for s in active
            )
            result.update(
                module.loss_metrics(
                    stats,
                    clip_low=actor.clip_ratio_low,
                    clip_high=actor.clip_ratio_high,
                )
            )
    for key in ("actor/actor/pg_loss", "actor/pg_loss"):
        if key in native_metrics:
            result["backend/verl/policy_loss"] = float(native_metrics[key])
            break
    return result
