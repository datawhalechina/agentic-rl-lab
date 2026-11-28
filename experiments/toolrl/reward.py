"""计算 ToolRL 的规则奖励：格式奖励 + 工具调用正确性奖励。

对齐官方实现 qiancheng0/ToolRL 的 verl/utils/reward_score/rlla.py：
- 格式奖励 R_format ∈ [0, 1]：按 ground truth 含哪些标签选择锚定正则，
  完全匹配给满分，否则给 0。
- 正确性奖励 R_correct ∈ [-3, 3]：工具名、参数名、参数值三项打分之和，
  除以最大可能分 S_max 后线性映射到 [min, max]。
- 总奖励 R = R_format + R_correct ∈ [-3, 4]。

与论文描述不同、但与官方代码一致的几处细节（以官方代码为准）：
- 预测调用与标准调用的对应关系是按工具名的贪心匹配，不是论文写的最优匹配。
- 工具名、参数名的 Jaccard 用多重集合（Counter）计算。
- ground truth 不含 <tool_call> 时，正确性奖励恒为 0。
- 参数值用 Python == 判等，不做任何归一化（"5" 与 5 不相等）。

官方用环境变量切换消融变体，这里改成显式的 RewardConfig。
"""

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal


Granularity = Literal["fine", "intermediate", "coarse", "strict"]


@dataclass(frozen=True)
class RewardConfig:
    """保存奖励尺度和粒度设置。"""

    # fine：工具名 + 参数名 + 参数值三项细粒度打分（论文主设置）。
    # intermediate：每个工具调用只看是否完全一致（官方 INTERMEDIATEREWARD）。
    # coarse：整组调用完全一致给满分，否则给最低分（官方 COARSEREWARD）。
    # strict：工具名、参数名的 Jaccard 改为完全匹配才得分（官方 REFINEDREWARD）。
    granularity: Granularity = "fine"
    correct_max: float = 3.0  # 正确性奖励上限；下限取相反数（官方 CORRECTMAX1 时为 1）。
    format_max: float = 1.0  # 格式奖励上限；下限固定为 0。
    # 打分前把第一个 "</think>\n\n" 归一成 "</think>\n"（官方实现没有这一步）。
    # Qwen3.5 的 chat template 习惯在 </think> 后写两个换行，而官方格式正则要求恰好一个；
    # 不归一化时 base 的格式通过率为 0%，格式奖励在训练中基本失效。
    normalize_think_newline: bool = False


@dataclass(frozen=True)
class RewardResult:
    """保存一次打分的总奖励及其分项。"""

    reward: float  # 总奖励 = format_reward + correct_reward。
    format_reward: float  # 格式分项。
    correct_reward: float  # 工具调用正确性分项。
    exact_match: bool  # 预测的工具调用列表是否与标准答案完全一致。


RESPONSE_ONLY_PATTERN = re.compile(r"^<think>.*?</think>\n<response>.*?</response>$", re.DOTALL)
TOOL_ONLY_PATTERN = re.compile(r"^<think>.*?</think>\n<tool_call>\n.*?\n</tool_call>$", re.DOTALL)
TOOL_AND_RESPONSE_PATTERN = re.compile(
    r"^<think>.*?</think>\n<tool_call>\n.*?\n</tool_call>\n<response>.*?</response>$",
    re.DOTALL,
)
THINK_ONLY_PATTERN = re.compile(r"^<think>.*?</think>$", re.DOTALL)


def format_reward(response: str, ground_truth: str, config: RewardConfig) -> float:
    """按 ground truth 中出现的标签组合，检查回复是否符合对应的严格格式。"""
    has_tool = "<tool_call>" in ground_truth
    has_response = "<response>" in ground_truth
    ok = False
    if has_response and not has_tool:
        ok = (
            RESPONSE_ONLY_PATTERN.search(response) is not None
            and response.count("<response>") == 1
            and response.count("</response>") == 1
        )
    elif has_tool and not has_response:
        ok = (
            TOOL_ONLY_PATTERN.search(response) is not None
            and response.count("<tool_call>") == 1
            and response.count("</tool_call>") == 1
        )
    elif has_tool and has_response:
        ok = (
            TOOL_AND_RESPONSE_PATTERN.search(response) is not None
            and response.count("<tool_call>") == 1
            and response.count("</tool_call>") == 1
            and response.count("<response>") == 1
            and response.count("</response>") == 1
        )
    else:
        ok = THINK_ONLY_PATTERN.search(response) is not None
    return config.format_max if ok else 0.0


def match_score(list1: list[Any], list2: list[Any], strict: bool = False) -> float:
    """计算两个列表的多重集合 Jaccard 相似度（忽略顺序）。"""
    if list1 == list2:
        return 1.0
    if strict or not list1 or not list2:
        return 0.0
    count1, count2 = Counter(list1), Counter(list2)
    intersection = sum(min(count1[key], count2[key]) for key in count1.keys() & count2.keys())
    union = len(list1) + len(list2) - intersection
    return intersection / union if union > 0 else 0.0


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """取第一个 <tool_call> 块，按行解析成 JSON 调用列表；任何异常都向上抛出。"""
    if "<tool_call>" not in text or "</tool_call>" not in text:
        raise ValueError("缺少 <tool_call> 标签")
    block = text.split("<tool_call>")[1].split("</tool_call>")[0].strip()
    return [json.loads(line) for line in block.split("\n")]


def tool_call_score(
    gt_tools: list[dict[str, Any]],
    pd_tools: list[dict[str, Any]],
    config: RewardConfig,
) -> float:
    """按官方贪心匹配规则计算正确性奖励，返回值落在 [-correct_max, correct_max]。"""
    max_reward, min_reward = config.correct_max, -config.correct_max
    if gt_tools == pd_tools:
        return max_reward
    if config.granularity == "coarse":
        return min_reward

    strict = config.granularity == "strict"
    score = match_score(
        [tool["name"] for tool in gt_tools],
        [tool["name"] for tool in pd_tools],
        strict=strict,
    )
    max_possible = 1.0
    used_indices: set[int] = set()

    for gt_tool in gt_tools:
        gt_name, gt_params = gt_tool["name"], gt_tool["parameters"]
        if config.granularity == "intermediate":
            max_possible += 1.0
        else:
            max_possible += 1.0 + len(gt_params)

        best_index, best_score = -1, 0.0
        for index, pd_tool in enumerate(pd_tools):
            if index in used_indices or pd_tool["name"] != gt_name:
                continue
            if config.granularity == "intermediate":
                if gt_tool == pd_tool:
                    best_index, best_score = index, 1.0
                    break
                continue
            pd_params = pd_tool["parameters"]
            param_score = match_score(list(gt_params.keys()), list(pd_params.keys()), strict=strict)
            value_score = sum(
                1.0 for key, value in gt_params.items() if key in pd_params and pd_params[key] == value
            )
            # 与官方一致：只有总分严格大于当前最好分才更新，总分为 0 的调用不计入匹配。
            if param_score + value_score > best_score:
                best_index, best_score = index, param_score + value_score

        if best_index >= 0:
            used_indices.add(best_index)
            score += best_score

    return (max_reward - min_reward) * score / max_possible + min_reward


def correctness_reward(response: str, ground_truth: str, config: RewardConfig) -> tuple[float, bool]:
    """返回 (正确性奖励, 是否完全一致)；回复无法解析时给最低分。"""
    if "<tool_call>" not in ground_truth:
        return 0.0, False
    gt_tools = parse_tool_calls(ground_truth)
    try:
        pd_tools = parse_tool_calls(response)
        return tool_call_score(gt_tools, pd_tools, config), gt_tools == pd_tools
    except Exception:  # 与官方一致：JSON 非法、缺字段、类型不对等一律按最低分处理
        return -config.correct_max, False


def score_response(response: str, ground_truth: str, config: RewardConfig | None = None) -> RewardResult:
    """给一条 assistant 回复打总分；response 应为去掉 chat 模板特殊符号后的文本。"""
    config = config or RewardConfig()
    response = response.strip()
    if config.normalize_think_newline:
        response = response.replace("</think>\n\n", "</think>\n", 1)
    fmt = format_reward(response, ground_truth, config)
    correct, exact = correctness_reward(response, ground_truth, config)
    return RewardResult(reward=fmt + correct, format_reward=fmt, correct_reward=correct, exact_match=exact)
