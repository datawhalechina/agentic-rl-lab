"""本章的题面、few-shot 与判分，取自 ``experiments/grpo/`` 下的脚本。"""

import re

from datasets import load_dataset

from local.types import Example
from local.upstream import load_module

SOURCE_SCRIPTS = ("01-demo-sync.py", "02-demo-async.py", "03-grpo.py")


def _source(name):
    """按名字取 ``experiments/grpo/`` 下的脚本。题面、few-shot、判分都以那份为准。"""
    if name not in SOURCE_SCRIPTS:
        raise ValueError(f"未知脚本：{name}")
    return load_module("grpo", name)


_original = _source("03-grpo.py")

QUESTION_SUFFIX = _original.QUESTION_SUFFIX
normalize_answer = _original.normalize_answer
stop_sequences = _original.get_stop_sequences
# grade_answer：取最后一个 \boxed{}，归一化后与标准答案比较。
score_response = _original.grade_answer


def prompt_messages(question, source_script="01-demo-sync.py"):
    """按指定原脚本的示例和题面后缀构造消息列表。"""
    # 01/02 的 QUESTION_SUFFIX 自带前导空格，03 没有。
    module = _source(source_script)
    return [
        *module.FEWSHOT_PREFIX,
        {"role": "user", "content": question + module.QUESTION_SUFFIX},
    ]


def build_prompt(tokenizer, question, source_script="03-grpo.py"):
    """使用指定原脚本和 tokenizer 构造题目的 prompt。"""
    return _source(source_script).build_prompt(tokenizer, question)


def group_advantages(rewards):
    """对同题至少两条回答的奖励减去组均值，不除标准差。"""
    if len(rewards) < 2:
        raise ValueError(f"需要同题至少两条完整回答，实际 {len(rewards)} 条")
    mean = sum(rewards) / len(rewards)
    return [reward - mean for reward in rewards]  # 不除标准差。


def load_examples(args):
    """读取 GSM8K 训练集并可选截断，提取最终答案后返回非空样本列表。"""
    rows = load_dataset("openai/gsm8k", "main", split="train")
    limit = args.max_train_samples
    if limit:
        rows = rows.select(range(min(limit, len(rows))))
    examples = []
    for index, row in enumerate(rows):
        match = re.search(r"####\s*(.+)", row["answer"])
        if match is None:
            raise ValueError(f"GSM8K row {index} 没有 #### 最终答案")
        examples.append(
            Example(str(index), row["question"], normalize_answer(match.group(1)))
        )
    if not examples:
        raise ValueError("GSM8K train 为空")
    return examples


def num_steps(args, dataset_size):
    """全量模式按样本数向上取整，否则返回配置的最大步数。"""
    if args.all_data:
        return (dataset_size + args.groups_per_step - 1) // args.groups_per_step
    return args.max_steps


def iter_batches(args, examples=None):
    """按原顺序生成题目批次；全量模式末批可不足，其余模式循环取样。"""
    examples = (
        load_examples(args) if examples is None else examples
    )  # 按原始数据顺序读取。
    size = args.groups_per_step
    for step in range(num_steps(args, len(examples))):
        start = step * size
        indices = (
            range(start, min(start + size, len(examples)))
            if args.all_data
            else [(start + k) % len(examples) for k in range(size)]
        )
        yield [examples[index] for index in indices]


def stop_token_ids(tokenizer):
    """返回去重后的 EOS 和 <|im_end|> ID。两个 ID 都不存在时抛出异常。"""
    ids = [] if tokenizer.eos_token_id is None else [tokenizer.eos_token_id]
    if "<|im_end|>" in tokenizer.get_vocab():
        ids.append(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    if not ids:
        raise ValueError("缺少 EOS / <|im_end|> 停止 token")
    return list(dict.fromkeys(ids))
