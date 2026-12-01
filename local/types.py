# 普通数据记录；只依赖标准库，Torch 与 verl 的任务代码均可导入。

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Example:
    id: str
    question: str
    answer: str


@dataclass
class Sample:
    question_id: str
    prompt_tokens: list[int]
    completion_tokens: list[int]
    sampling_logprobs: Any  # 生成时记录的原模型 logprob：冻结的 CPU Tensor 或 float 列表
    reward: float
    advantage: float = 0.0
    text: str = ""
    # 只有需要拆开监控的章（GSPO）才填；其余后端保持 None。
    base_reward: float | None = None
    correct: bool | None = None
    valid_format: bool | None = None
