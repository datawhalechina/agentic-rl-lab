"""GSPO 本章任务；Torch 与 verl 两个后端共用。"""

from dataclasses import dataclass
import math
from pathlib import Path

from experiments.gspo.data import ExampleCursor, shuffled_examples
from experiments.gspo.reward import score_answer
from local.types import Example, Sample

CHAPTER_DIR = Path(__file__).resolve().parents[1]
QUESTION_SUFFIX = (
    "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
)
DEFAULT_LORA_TARGETS = (
    "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,"
    "in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj"
)


@dataclass
class RolloutSample(Sample):
    """本章的 rollout 记录：在共享 Sample 之上带 score_answer 的奖励字段。

    奖励字段来自 ``experiments/gspo/reward.py`` 的判分结果。
    trainable 由 collect_rollouts 按 group.usable and not group.degenerate 计算。
    """

    base_reward: float | None = None
    correct: bool | None = None
    valid_format: bool | None = None
    trainable: bool = True


def prompt_messages(question):
    """为题目追加答案格式要求，返回一条用户消息。"""
    return [{"role": "user", "content": question.strip() + QUESTION_SUFFIX}]


def score_response(text, answer, completion_tokens=None):
    """按最后一个完整 boxed 答案返回 0/1 正确性奖励。"""
    return score_response_details(text, answer, completion_tokens).shaped_reward


def score_response_details(text, answer, completion_tokens=None):
    """调用章节评分器，返回原始奖励、训练奖励和答案格式等信息。"""
    return score_answer(text, answer, completion_tokens=completion_tokens or 0)


def group_advantages(rewards):
    """用组内均值和样本标准差归一化奖励；标准差为零时返回全零优势。"""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    variance = (
        sum((reward - mean) ** 2 for reward in rewards) / (len(rewards) - 1)
        if len(rewards) > 1
        else 0.0
    )
    std = math.sqrt(variance)  # N−1 样本标准差。
    return (
        [(reward - mean) / (std + 1e-8) for reward in rewards]
        if std
        else [0.0] * len(rewards)
    )


def load_examples(args):
    """按 seed 打乱训练题，应用样本上限，再转换为共用的 Example。"""
    rows = shuffled_examples(args.data, args.seed)
    if getattr(args, "max_train_samples", 0):
        rows = rows[: args.max_train_samples]
    return [Example(row.id, row.question, row.answer) for row in rows]


def iter_batches(args, examples=None):
    """按训练步数从数据游标逐批取题，每轮取 groups_per_step 道题。"""
    cursor = ExampleCursor(load_examples(args) if examples is None else examples)
    for _ in range(args.max_steps):
        yield cursor.take(args.groups_per_step)


def stop_token_ids(tokenizer):
    """返回一个聊天停止 token 的 ID；停止符无法编码成单个 token 时抛出异常。"""
    marker = tokenizer.eos_token or "<|im_end|>"  # 使用单 token 的聊天停止符。
    ids = tokenizer.encode(marker, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError("本例需要单 token 的 chat 停止符")
    return [int(ids[0])]
