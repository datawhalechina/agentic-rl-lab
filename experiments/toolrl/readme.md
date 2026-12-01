# 用 PyTRIO 复现 ToolRL：只靠奖励设计，教小模型学会调用工具

> 想跳过正文直接运行？请查看 [快速启动指南](./start.md)：准备数据 → 训练 → 评测。

> **代码与复现资源**
>
> - 本文完整代码：[experiments/toolrl](https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/toolrl)
> - SwanLab 训练记录：[toolrl-qwen35-4b-step20-main](https://swanlab.cn/@zb/agentic-rl-lab-toolrl/v1/c3mr89/runs/c5js8ady/chart)（主实验）、[toolrl-qwen35-4b-step20-prefill](https://swanlab.cn/@zb/agentic-rl-lab-toolrl/v1/c3mr89/runs/fk5rmk84/chart)（预填 `<think>` 消融）、[toolrl-qwen35-4b-step20-prefill-strict-legacy](https://swanlab.cn/@zb/agentic-rl-lab-toolrl/v1/c3mr89/runs/24fv1dmy/chart)（预填 `<think>` + 官方严格格式，对照组）
> - ToolRL 论文：[ToolRL: Reward is All Tool Learning Needs](https://arxiv.org/abs/2504.13958)
> - 官方代码：[qiancheng0/ToolRL](https://github.com/qiancheng0/ToolRL)

Search-R1 和 ReTool 都是对一个固定工具的调用进行的RL训练；而真实 Agent 面对的是每次都不一样的工具列表，ToolRL 研究的就是这个场景。

先放结论：在 Qwen3.5-4B 上用 LoRA 训练 20 步（花费不到 ¥8），格式通过率从 30% 升到 90%，完全匹配率从 30% 升到 60%；换到训练时没见过的 BFCL，Non-Live AST 平均分也从 54.8% 升到 90.6%。

| 模型（贪心解码） | 平均 Reward | 格式通过率 | 完全匹配率 | BFCL Non-Live AST 平均 |
| --- | ---: | ---: | ---: | ---: |
| Base（Qwen3.5-4B） | 0.95 | 30.0% | 30.0% | 54.8% |
| RL Step 10 | 2.68 | 88.8% | 55.7% | 89.0% |
| RL Step 20 | 2.68 | 90.0% | 60.0% | 90.6% |

前三列来自原数据集里留出的 80 条 ToolRL test。平均 Reward 的范围是 [-3, 4]。这里的 **完全匹配率（EM）** 只统计标准答案含工具调用的 70 条样本：模型输出的工具调用列表（工具名、参数名、参数值、顺序）必须与标准答案完全一致才算 1。最后一列是 BFCL v4 Non-Live 四个 AST 类别的平均准确率，详见下文"BFCL 评测"。

## ToolRL 是从哪里来的？

ToolRL 是 Cheng Qian 等人 2025 年在 UIUC 提出的工作，全名是：

> ToolRL: Reward is All Tool Learning Needs

ToolRL并没有提出新的算法，用的依然是GRPO。ToolRL的亮点在于对reward的设计上，因为在做 RL 训练时，工具调用并不像数学题那样有"唯一的正确答案"，奖励怎么设计会很大程度影响RL的效果；原文也在分析阶段对不同粒度的奖励设计进行了消融实验，验证了细粒度奖励设计对于RL效果的提升的重要性，我们这里借助PyTRIO实现的是文章中粒度最细的奖励设计实验。

## ToolRL 的训练方式

ToolRL里每条样本是一个"单步决策"：给定工具列表和对话历史（包括先前的`<user>`/`<think>`/`<tool_call>`/`<response>`/`<obs>`，都直接用数据集现成的history，而不是模型采样的history），模型只需要生成**下一步**回复。

![ToolRL 单步工具调用 rollout 与 GRPO 训练闭环](./images/toolrl-single-step-rollout.png)

```text
system: 可用工具列表（名称、描述、参数 schema）+ 输出格式要求
user:   **Dialogue Records History**
        <user> 用户的请求 </user>
        （多步轨迹中，之前的 <tool_call> 和 <obs> 也拼在这里）
```

模型的输出格式是固定的：

```text
<think> 推理过程 </think>
<tool_call>
{"name": "工具名", "parameters": {...}}
{"name": "另一个工具", "parameters": {...}}
</tool_call>
```

或者不调用工具、直接回答：

```text
<think> 推理过程 </think>
<response> 给用户的回复 </response>
```

有两点和 Search-R1、ReTool 很不一样：

1. **训练时不执行工具。** 官方把多步轨迹拆成单步样本，对话历史直接拼进 prompt。Reward 只比较"模型想调用什么"和"标准答案调用了什么"。所以这一篇没有沙箱、没有搜索后端，也没有多轮 rollout。
2. **每条样本的工具都不一样。** 工具列表写在每条样本自己的 system prompt 里，模型无法靠记住某几个工具名拿分。

我个人感觉，ToolRL 的训练方式介于 ORM 和 PRM 之间，又带一点 SFT 的味道。

从整个任务来看，它像 PRM：一条多步轨迹被拆成很多单步样本，每一步都有自己的奖励，信号非常稠密。但落到每一条样本上，它其实是 ORM：只检查这一步最后输出的工具调用对不对，不给中间的推理过程打分，更不会逐 token 地评估推理写得好不好。

SFT 的味道来自它的输入。Search-R1 里，模型当前步的推理建立在它自己之前采样出的轨迹上；而 ToolRL 的每一次单步采样都基于数据集给定的 ground truth 历史对话，有点像 SFT 里的 teacher forcing。也正因为历史是固定的，每一步该调用什么工具都有自己的标准答案，才能逐步计算奖励。

## ToolRL 的奖励设计

ToolRL的奖励设计是整篇论文的核心。总奖励由格式奖励（format reward）和正确性奖励（correctness reward）两部分组成：

```text
R = R_format + R_correct,   R_format ∈ [0, 1],  R_correct ∈ [-3, 3]
```

![ToolRL 格式奖励与正确性奖励的计算示例](<./images/toolrl-format-and-correctness-reward.png>)

### 格式奖励

论文的格式奖励是一个 0/1 判定：模型输出必须包含标准答案要求的全部特殊标签，并且顺序正确。

$$
\mathcal{R}_{\text{format}} =
\begin{cases}
1, & \text{所有必需字段都出现且顺序正确} \\
0, & \text{否则}
\end{cases}
\qquad \mathcal{R}_{\text{format}} \in \{0, 1\}
$$

这部分代码以官方代码为准：**按标准答案里出现了哪些标签**，选用不同的正则匹配。

| 标准答案包含 | 要求的输出结构 | 额外检查 |
| --- | --- | --- |
| 只有 `<response>` | `<think>…</think>` 换行 `<response>…</response>` | `<response>` 恰好出现 1 次 |
| 只有 `<tool_call>` | `<think>…</think>` 换行 `<tool_call>` 换行 … 换行 `</tool_call>` | `<tool_call>` 恰好出现 1 次 |
| 两者都有 | 上面两种结构依次拼接 | 两种标签各恰好 1 次 |
| 两者都没有 | 只有 `<think>…</think>` | — |

#### 代码实现

格式奖励实现在 [`reward.py`](./reward.py) 的 `format_reward`，正则逐字移植自官方 `rlla.py`：

```python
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
```

这几条正则比论文的文字描述要更加严格，有三点值得注意：

- **以 `^` 和 `$` 锚定首尾**：输出必须以 `<think>` 开头、以闭合标签结尾，前后不能有任何多余内容。
- **换行必须恰好一个**：`</think>` 和下一个标签之间只能有一个 `\n`。Qwen3.5 习惯在这里写两个换行，所以我们在打分前做了一次换行符归一化（见下文"第四步：用格式和正确性奖励打分"）：

  ```python
  if config.normalize_think_newline:
      response = response.replace("</think>\n\n", "</think>\n", 1)
  ```

- **所有调用必须放在同一个 `<tool_call>` 块里**，每行一个 JSON。拆成多个块会因为 `<tool_call>` 出现不止 1 次而得 0 分。正确性奖励也只解析第一个 `<tool_call>` 块，所以拆块会同时丢掉格式分和后面那些调用的正确性分。这点与数据集中ground truth和系统提示词要求的格式一致。

### 正确性奖励

我们将模型预测（Prediction）的工具调用记作 $P = \{P_1, \dots, P_m\}$，标准答案（Ground Truth）的工具调用记作 $G = \{G_1, \dots, G_n\}$。论文把正确性奖励拆成三个层级分别打分。

**第一层：工具名匹配。** $N_G$、$N_P$ 分别是标准答案和预测中出现的工具名集合：

$$
r_{\text{name}} = \frac{|N_G \cap N_P|}{|N_G \cup N_P|} \in [0, 1]
$$

**第二层：参数名匹配。** 对每个标准调用 $G_j$ 和与它配对的预测调用，比较两边参数名集合（$\text{keys}(P_G)$、$\text{keys}(P_P)$）的 Jaccard 相似度，再对所有标准调用求和：

$$
r_{\text{param}} = \sum_{G_j \in G} \frac{|\text{keys}(P_G) \cap \text{keys}(P_P)|}{|\text{keys}(P_G) \cup \text{keys}(P_P)|} \in [0, |G|]
$$

**第三层：参数值匹配。** 对标准调用的每个参数 $k$，预测值与标准值完全相等记 1 分：

$$
r_{\text{value}} = \sum_{G_j \in G} \sum_{k \in \text{keys}(G_j)} \mathbb{1}\left[P_G[k] = P_P[k]\right] \in \left[0, \sum_{G_j \in G} |\text{keys}(G_j)|\right]
$$

三层相加得到总匹配分，它的上限 $S_{\max}$ 由三部分组成：工具名 1 分、每个标准调用的参数名 1 分、每个标准参数的参数值 1 分：

$$
r_{\text{match}} = r_{\text{name}} + r_{\text{param}} + r_{\text{value}}, \qquad S_{\max} = 1 + |G| + \sum_{G_j \in G} |\text{keys}(G_j)|
$$

论文在 $P$ 和 $G$ 之间寻找使总匹配分最大的配对，记这时的总分为 $R_{\max}$，再线性映射到 $[-3, 3]$：

$$
\mathcal{R}_{\text{correct}} = 6 \cdot \frac{R_{\max}}{S_{\max}} - 3 \in [-3, 3]
$$

最终奖励为 $\mathcal{R}_{\text{final}} = \mathcal{R}_{\text{format}} + \mathcal{R}_{\text{correct}} \in [-3, 4]$。

#### 代码实现

正确性奖励实现在 [`reward.py`](./reward.py)，逐行移植自官方的 `rlla.py`。工具名和参数名的 Jaccard 都由 `match_score` 计算：

```python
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
```

三层打分、$S_{\max}$ 和最后的线性映射都在 `tool_call_score` 里（下面略去了类型标注，以及消融用的 `intermediate` / `coarse` / `strict` 分支）：

```python
def tool_call_score(gt_tools, pd_tools, config) -> float:
    max_reward, min_reward = config.correct_max, -config.correct_max
    if gt_tools == pd_tools:
        return max_reward

    # 第一层：工具名匹配 r_name
    score = match_score(
        [tool["name"] for tool in gt_tools],
        [tool["name"] for tool in pd_tools],
    )
    max_possible = 1.0  # S_max 中工具名的 1 分
    used_indices: set[int] = set()

    for gt_tool in gt_tools:
        gt_name, gt_params = gt_tool["name"], gt_tool["parameters"]
        max_possible += 1.0 + len(gt_params)  # S_max 中参数名的 1 分 + 参数值的 |keys(G_j)| 分

        # 在同名、尚未被占用的预测调用里，找总分最高的一个与 G_j 配对
        best_index, best_score = -1, 0.0
        for index, pd_tool in enumerate(pd_tools):
            if index in used_indices or pd_tool["name"] != gt_name:
                continue
            pd_params = pd_tool["parameters"]
            # 第二层：参数名匹配 r_param
            param_score = match_score(list(gt_params.keys()), list(pd_params.keys()))
            # 第三层：参数值匹配 r_value
            value_score = sum(
                1.0 for key, value in gt_params.items() if key in pd_params and pd_params[key] == value
            )
            if param_score + value_score > best_score:
                best_index, best_score = index, param_score + value_score

        if best_index >= 0:
            used_indices.add(best_index)
            score += best_score

    # R_correct = (max - min) · score / S_max + min，默认即 6 · score / S_max − 3
    return (max_reward - min_reward) * score / max_possible + min_reward
```

预测调用的解析放在外层的 `correctness_reward` 里：只取第一个 `<tool_call>` 块，按行解析 JSON。任何解析失败（JSON 非法、缺少 `name` / `parameters` 字段等）都直接给最低分 $-3$；标准答案不含工具调用时，正确性奖励固定为 0。

代码与公式有两处不同，以官方代码为准（下文第四步还会详细列出）：

- **配对方式**：论文写的是使总分最大的最优匹配，代码是按标准调用的顺序，在同名预测调用里**贪心**挑当前得分最高的一个。
- **Jaccard 的计算**：论文写的是集合，代码用 `Counter` 按**多重集合**计算，重复出现的工具名会被分别计数。

ToolRL的奖励设计非常细致，细粒度的奖励设计使得模型获得的信号更加稠密。在常见的0/1 奖励设计里，"工具选对了但参数写错一个"和"完全乱写"拿的分数一样，模型收到稀疏的0/1信号后，无法判断那些只有一点做不好的rollout和表现完全糟糕的rollout之间的区别；拆开做细致的奖励设计，模型才能真正知道自己离正确答案还差多少。

### 论文的主要发现

| 发现 | 论文证据（Qwen2.5 / Llama3.2，BFCL V3） |
| --- | --- |
| 冷启动 GRPO 最好 | 3B：Raw 33.04 → GRPO 52.98；先 SFT 再 GRPO 反而只有 46.42 |
| 奖励越细越好 | 细粒度 > 中间粒度 > 粗粒度（1.5B：40.71 / 37.65 / 36.72） |
| 长度奖励对小模型有害 | 鼓励长思考会让 1.5B 从 46.20 掉到 33.23 |
| PPO 不如 GRPO 稳定 | 同样的奖励，PPO 冷启动 3B 只有 51.15 |

## 我们是怎么复现的？

| | 官方 | 本文 |
| --- | --- | --- |
| 训练框架 | veRL，2 × A100 80GB | PyTRIO 远程训练 |
| 模型 | Qwen2.5-1.5B/3B/7B-Instruct 等 | Qwen3.5-4B（PyTRIO 当前可训练的最小模型） |
| 微调方式 | 全参数，lr 1e-6 | LoRA rank 32，lr 4e-5 |
| 每步题数 | 512 | 32 |
| 组大小 | 4 | 4 |
| KL | 不加 | 不加 |
| Prompt 结尾 | `<\|im_start\|>assistant\n`，模型自己写出 `<think>` | 相同（删掉 Qwen3.5 模板插入的空思考块），见下文"第二步：把工具列表写进 prompt" |
| 奖励 | rlla.py | 逐行移植，见下文"第四步：用格式和正确性奖励打分" |
| 评测 | BFCL / API-Bank / Bamboogle | 留出的 80 条 test + BFCL v4 Non-Live（1240 题，自实现 AST 检查） |

基于 PyTRIO 提供的模型库，我们选用 Qwen3.5-4B 进行实验复现，虽然我们的绝对数字不能和原论文直接比，但只比较同一模型训练前后的变化也能窥见算法的实用性。

![本文复现的完整流程：单步 rollout、格式奖励与正确性奖励（按官方代码贪心配对）](./images/toolrl-rollout-and-reward.png)

代码结构：

```text
experiments/toolrl/
  prepare_data.py   下载官方 rlla_4k，固定 seed 切分 train/test
  data.py           读取 JSONL
  protocol.py       prompt 渲染与 completion 还原
  reward.py         格式 + 正确性奖励（移植自官方 rlla.py）
  train.py          GRPO 训练循环
  eval.py           test 集评测
  bfcl_eval.py      BFCL Non-Live 评测
  bfcl_checker.py   BFCL AST 检查（移植自官方 ast_checker）
  analysis.py       训练曲线与评测对比图
  start.md          快速启动指南
```

## 第一步：准备问题和标准答案

官方数据 `rlla_4k` 由三部分组成：ToolACE 2K、Hammer 1K、xLAM 1K。其中 Hammer 那部分把工具名和参数名替换成了随机字符串（例如 `5r2DApZIxAmzu8q`），迫使模型去读 schema，而不是记住名字。

本文按官方预处理脚本的做法，用 seed 31415 打乱后留出 2% 作为 test：

| | 条数 | 含工具调用 | 只有 `<response>` |
| --- | ---: | ---: | ---: |
| train | 3920 | 3448（88%） | 472 |
| test | 80 | 70 | 10 |

每条标准答案的调用数：1 个占 52%，2 个占 32%，3 个及以上占 16%。Prompt 中位数约 800 token，超过 2048 token 的样本在训练前过滤掉（与官方 `max_prompt_length` 一致）。

下载数据命令如下：

```bash
uv run python experiments/toolrl/prepare_data.py
```

脚本会从官方仓库 [qiancheng0/ToolRL](https://github.com/qiancheng0/ToolRL) 下载 `dataset/rlla_4k_raw/rlla_rl.json`（约 15 MB，4000 条），用固定 seed 打乱后留出 2% 作为 test，写入：

```text
experiments/toolrl/datasets/train.jsonl   3920 条
experiments/toolrl/datasets/test.jsonl      80 条
```

## 第二步：把工具列表写进 prompt

ToolRL 每条样本自带 system prompt，里面写好了工具列表和输出格式（`<think>` / `<tool_call>` / `<response>`）；多步轨迹已被官方拆成单步，对话历史拼进了 user 消息。所以这里不用 Qwen 原生的 `tools=` 参数，而是把 instruction 原样作为 system 消息。对比 Search-R1中要自己声明一个 search 工具，这里工具列表每条样本都不一样。

Prompt 渲染在 [`protocol.py`](./protocol.py)：

```python
def build_messages(instruction: str, user_input: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": user_input},
    ]


EMPTY_THINK_BLOCK = "<think>\n\n</think>\n\n"
GENERATION_PROMPT = "<|im_start|>assistant\n"


def render_prompt(tokenizer, instruction, user_input, think_prefill=False) -> str:
    text = tokenizer.apply_chat_template(
        build_messages(instruction, user_input),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=think_prefill,
    )
    if think_prefill:                      # 消融：prompt 以 "<think>\n" 结尾
        return text
    if not text.endswith(GENERATION_PROMPT + EMPTY_THINK_BLOCK):
        raise ValueError(...)
    return text[: -len(EMPTY_THINK_BLOCK)]  # 默认：删掉空思考块，与官方 prompt 一致
```

这里最需要说明的是 `<think>` 的处理，也就是 prompt 为什么停在 `<|im_start|>assistant\n`：

ToolRL 要求模型自己写 `<think>...</think>`。最直觉的做法是关掉 Qwen3.5 的原生 thinking（`enable_thinking=False`）。但实测发现，这时模板会在 prompt 末尾自动插入一个空的思考块：

```text
<|im_start|>assistant
<think>

</think>

```

模型看到"已经想完了"，就直接输出 `<tool_call>`，格式奖励永远是 0。

三种可选的做法：

| 做法 | prompt 结尾 | 特点 |
| --- | --- | --- |
| 关闭 thinking | 空思考块 `<think>\n\n</think>\n\n` | 模型直接输出 `<tool_call>`，格式奖励恒为 0 |
| 关闭 thinking，但删掉空思考块 | `<\|im_start\|>assistant\n` | 与官方一致，`<think>` 由模型自己写出 |
| 开启 thinking | `<think>\n` | 免掉了"写出 `<think>`"这项格式要求 |

三种做法里，"删掉空思考块"与官方代码一致——官方基于 Qwen2.5-Instruct，模板里没有 `<think>`，prompt 以 `<|im_start|>assistant\n` 结尾，模型要自己写出 `<think>`，格式奖励的正则以 `^<think>` 开头，也在检查这一点。

Qwen3.5 的 chat template 只有两种形态：关闭 thinking 时末尾是空思考块，开启 thinking 时末尾是 `<think>\n`。删掉空思考块后，prompt 以 `<|im_start|>assistant\n` 结尾，这是模型在两种模式下都没见过的形态，原本担心第一个 token 不一定是 `<think>`。实测这个担心并不成立：Base 在 test 的 80 条和 BFCL 的 1240 条上，输出全部主动以 `<think>` 开头。

最终采用删掉空思考块：prompt 以 `<|im_start|>assistant\n` 结尾，completion 不需要补任何前缀。开启 thinking（在 prompt 末尾预填 `<think>\n`）保留为 `--think-prefill` 开关，作为消融对照，结果见下文"消融：预填 `<think>`"。

## 第三步：一次采样就是一条完整轨迹

ToolRL 训练时不执行工具，模型生成的下一步回复就是整条轨迹，没有多轮、也没有 observation。所以不需要 Search-R1 第三步那样让轨迹在搜索后分叉，同一道题直接一次采 4 条即可。

[`train.py`](./train.py) 把整批 32 道题并发提交，每题一次采 `group_size` 条：

```python
tasks = [
    sampling_client.sample_async(
        prompt=trio.ModelInput.from_ints(prompt),
        num_samples=group_size,
        sampling_params=params,
        return_text=True,
    )
    for prompt in prompts
]
results = await asyncio.gather(*tasks)
```

采样结果要先还原成完整的 assistant 回复才能打分（[`protocol.py`](./protocol.py) 的 `completion_to_response`）：

```python
def completion_to_response(text: str, tokenizer, think_prefill=False) -> str:
    text = text.rstrip()
    stripped = True
    while stripped:                       # 去掉末尾的 <|im_end|> 等停止符
        stripped = False
        for stop in stop_sequences(tokenizer):
            if text.endswith(stop):
                text = text[: -len(stop)].rstrip()
                stripped = True
    return (ASSISTANT_PREFIX if think_prefill else "") + text  # 只有预填时才补回 "<think>\n"
```

PyTRIO 返回的 text 会带上命中的停止符，不去掉的话格式正则里的 `$` 永远匹配不上。默认不预填时，`<think>` 由模型自己写出，completion 本身就是完整回复；只有 `--think-prefill` 时 `<think>\n` 写在 prompt 里，打分前才需要补回开头。

## 第四步：用格式和正确性奖励打分

奖励的公式已在上文"ToolRL 的奖励设计"中给出，这一步只讲落地时的取舍。

奖励实现在 [`reward.py`](./reward.py)。官方用环境变量切换消融变体，这里改成显式的 `RewardConfig`：

```python
@dataclass(frozen=True)
class RewardConfig:
    granularity: Granularity = "fine"   # fine / intermediate / coarse / strict
    correct_max: float = 3.0
    format_max: float = 1.0
```

论文和官方代码有几处不一致，本文**以官方代码为准**：

| 论文描述 | 官方代码实际行为 |
| --- | --- |
| 预测与标准调用做最优匹配 | 按工具名贪心匹配 |
| 集合 Jaccard | 多重集合（Counter）Jaccard |
| 标准答案无工具调用时未定义 | 正确性奖励恒为 0 |
| — | 参数值用 `==` 判等，`"5"` 与 `5` 不相等 |

即使 prompt 已经和官方一致，Base 按官方严格格式的格式通过率也只有 1.2%（80 条中 1 条），原因是 Qwen3.5 习惯在 `</think>` 后写**两个**换行，而官方正则要求恰好一个。如果把双换行归一成单换行，base 的格式通过率会变成 30%。

本文选择**归一化双换行符**，不让模型自己的输出习惯影响我们的训练过程。

## 第五步：在同一道题内部计算 Advantage

与仓库 GRPO 章节只减均值不同，ToolRL 论文的公式还除以了组内标准差：

$$
A_i = \frac{r_i - \mu}{\sigma + \eta}, \qquad
\mu = \frac{1}{4} \sum_{j=1}^{4} r_j, \qquad
\sigma = \sqrt{\frac{1}{4} \sum_{j=1}^{4} \left(r_j - \mu\right)^2}
$$

其中 4 是组大小（同一道题的采样条数），$\eta = 10^{-6}$ 防止组内 reward 全部相同时除以 0。

```python
centered = rewards - rewards.mean()
if normalize_std:
    centered = centered / (rewards.std() + ADVANTAGE_EPS)
```

个人认为这里标准化是有意义的：ToolRL 的 reward 范围是 [-3, 4]，不同题目的组内方差差别很大；只有 `<response>` 的样本最高只有 1 分，而对于有`<tool_call>`的样本最高可以到 4 分。当然，实验也设置了消融方法，可以加 `--no-std-norm` 做对照实验。

组内所有采样 reward 相同时 advantage 为 0，这些样本不上传训练。训练初期只有 `<response>` 的样本（约 12%）几乎必然是退化组：它们的正确性奖励恒为 0，格式又几乎全部不合格（Base 在 test 的 10 条这类样本中只通过 1 条）。

## 第六步：只有模型生成的 token 参与 Loss

和 Search-R1 第六步一样的思路，但 ToolRL 是单步，只有 prompt 和 completion 两段，没有工具返回的 observation。

[`train.py`](./train.py) 的 `build_datum` 把一条采样拼成 PyTRIO `ppo` loss 需要的 Datum：

```python
observation_len = len(sample.prompt_tokens) - 1
input_tokens = sample.prompt_tokens + sample.tokens[:-1]
target_tokens = [0] * observation_len + sample.tokens
logprobs = [0.0] * observation_len + sample.logprobs
advantages = [0.0] * observation_len + [sample.advantage] * len(sample.tokens)
```

然后我们将 prompt 位置的 advantage 全部置 0，只有模型生成的 completion token 参与 loss 的计算。

随后构造 PyTRIO `Datum`：

```python
datum = trio.Datum(
    model_input=trio.ModelInput.from_ints(input_tokens),
    loss_fn_inputs={
        "target_tokens": np.asarray(target_tokens, dtype=np.int64),
        "logprobs": np.asarray(logprobs, dtype=np.float32),
        "advantages": np.asarray(advantages, dtype=np.float32),
    },
)
```

`input_tokens`、`target_tokens`、`logprobs` 和 `advantages` 必须经过同一次自回归右移，并且长度严格一致：第 t 个位置的输入预测的是第 t+1 个 token，所以 input 去掉了 completion 的最后一个 token，target 去掉了 prompt 的第一个 token（prompt 部分用 0 占位）。`build_datum` 会检查四者长度，不一致直接报错。

`logprobs` 是 PPO 重要性比率里的旧策略概率，必须来自 rollout 时的 sampler：每一步先用当前 LoRA 权重导出 sampler 再采样（见第七步），采样时返回的 logprobs 直接存下来，不能在模型更新后重新计算。

## 第七步：用整批轨迹更新策略

[`train.py`](./train.py) 的每一步：

1. 导出当前 LoRA 权重，创建 sampler，保证 on-policy；
2. 整批 32 道题并发采样，每题 4 条；
3. 用 `reward.py` 打分，按题计算标准化 advantage；
4. 跳过 advantage 为 0 的样本，其余按 padding 面积装箱成 micro-batch；
5. 每个 micro-batch 按样本占比加权后 `forward_backward`（PyTRIO 内置 `ppo` loss，clip ε=0.2）；
6. 整批只 `optim_step` 一次。

一批样本被装进多个 micro-batch，每个 micro-batch 分别 `forward_backward` 后累积梯度；把第 k 个 micro-batch 的 advantage 乘以 n_k / N，累积结果才等价于对全部样本取均值。

```python
weight = np.float32(len(micro_batch) / total_samples)
advantages = inputs["advantages"].to_numpy() * weight
```

## 实验结果

### 冒烟测试

正式训练前先跑 2 步，每步 4 题 × 4 采样，确认 prompt 拼接、奖励打分和远端训练都能跑通：

```bash
uv run python experiments/toolrl/train.py --max-steps 2 --questions-per-batch 4 --group-size 4 --save-every 0 --swanlab-mode disabled
```

第 0 步会打印 prompt 末尾和第一条采样（下面省略了思考过程和 `<response>` 的大部分内容）：

```text
可用训练样本 3899 条（prompt ≤ 2048 tokens）
============================== prompt 末尾（含特殊符号）==============================
<user> Please fetch the drivers from the 2019 F1 season and the next set of supported coins using the cursor 'next_page'. </user><|im_end|>
<|im_start|>assistant

============================== 第一条采样 ==============================
<think>
...
Let me make both tool calls simultaneously.
</think>

<tool_call>
{"name": "drivers", "parameters": {"season_id": 2019}}
</tool_call>
<tool_call>
{"name": "get_supported_coins_handler", "parameters": {"cursor": "next_page"}}
</tool_call>
<response>
Sure! Here are the results for your requests:
...
</response>
stop_reason='stop' reward=RewardResult(reward=0.0, format_reward=0.0, correct_reward=0.0, exact_match=False)
========================================================================
step=1/2 time=20.4s loss=0.0549 datums=16 reward=1.764 format=0.500 correct=1.264 exact=0.500 degenerate=0.00
step=2/2 time=27.2s loss=0.1941 datums=12 reward=2.250 format=0.625 correct=1.625 exact=0.438 degenerate=0.25
Saved sampler weights: trio://run_ediuxk7gmpwi/sampler_weights/toolrl-qwen35-4b-final-weights
```

从这段输出可以确认三件事：

- prompt 以 `<|im_start|>assistant\n` 结尾，第一条采样由模型自己写出了 `<think>`；
- 采样、打分、`forward_backward` 和保存权重都能跑通，每步约 24 秒；`datums` 是去掉 advantage 为 0 的样本后实际参与训练的条数（满额 16 条）；
- 开启 `</think>` 换行归一化后，格式奖励不再恒为 0，两步的格式通过率分别是 50% 和 62.5%，模型从第一步起就能拿到格式信号。

第一条采样也展示了 Base 模型最典型的两个问题：两个调用写成了两个 `<tool_call>` 块，调用工具后又编造了一段 `<response>`，所以这条的格式奖励是 0。这两个问题都由 RL 训练纠正，见下文"test 集评测"。

冒烟花费：¥0.15。

### 20-step 训练

#### 训练曲线

![20 步训练的格式通过率、完全匹配率、生成长度与退化组比例](./images/training_curves.png)

格式通过率第 4 步左右升到 90% 以上，说明模型非常快就学到了正确格式的写法；完全匹配率噪声大但整体上升；生成token长度从约 195 降到约 130；退化组比例逐步升高到约 0.75，意味着后期多数题目没有训练信号。

#### test 集评测

![Base 与 Step 10 / Step 20 在 80 条 test 上的格式通过率与完全匹配率](./images/eval_comparison.png)

格式通过率从训练前的 30% → 训练后的 90%；完全匹配率 30% → 60%（20step模型权重，70 条中新答对 22 条、丢 1 条）；只该回复的 10 条样本（标准答案里只有`<response>`）格式通过率只从 10% 升到 20%（1 条 → 2 条），仍然很低，模型更倾向于调用工具而不是生成文本回复。

![Base 与 Step 10 / Step 20 输出中的格式问题计数与平均生成长度](./images/eval_behaviors.png)

多个 `<tool_call>` 块从 32 条降到 0，模型学会了一次只调用一个`<tool_call>`的写法；调用工具后又编造 `<response>` 从 24 条降到 0，模型的生成更加规范；平均生成长度 272 → 142，逐渐降低。

#### BFCL 评测

BFCL v4 Non-Live 子集，贪心解码，使用自实现的 AST 检查（见 [`bfcl_checker.py`](./bfcl_checker.py)），不能与官方排行榜直接比较：

| 类别 | 题数 | Base | Step 10 | Step 20 |
| --- | ---: | ---: | ---: | ---: |
| simple_python | 400 | 91.0% | 91.0% | 90.2% |
| multiple | 200 | 92.0% | 93.5% | 94.0% |
| parallel | 200 | 23.0% | 87.0% | 89.5% |
| parallel_multiple | 200 | 13.0% | 84.5% | 88.5% |
| **Non-Live AST 平均** | | **54.8%** | **89.0%** | **90.6%** |
| irrelevance | 240 | 87.1% | 82.5% | 82.5% |
| 平均生成长度（token） | | 278 | 161 | 147 |

![Base 与 Step 10 / Step 20 在 BFCL Non-Live 各类别上的准确率](./images/bfcl_comparison.png)

提升几乎全部来自 parallel 两类——Base Model有 349 条输出把多个调用拆成多个 `<tool_call>` 块，按官方 handler 只解析最后一块，因而 322 条被判为调用数量不对；Step 20 多块输出为 0。simple / multiple 本来就在 90% 以上，基本不变；irrelevance 从 87.1% 降到 82.5%，"不该调用却调用了工具"的错误从 31 条增加到 42 条，与 test 集上"更倾向于调用工具"的现象一致。说明这 20 步训练主要纠正的是输出协议，而不是选函数、填参数的能力本身。

### 消融：预填 `<think>`

主实验的 prompt 与官方一致，停在 `<|im_start|>assistant\n`，`<think>` 由模型自己写出。另一种做法是开启 Qwen3.5 的 thinking 渲染，让 prompt 以 `<think>\n` 结尾，模型直接续写思考内容，格式奖励里"写出 `<think>`"这一项就被免掉了。用 `--think-prefill` 开关，在其余参数完全相同的条件下训练了 20 步作为对照：

| 指标 | Base 不预填 | Base 预填 | Step 20 不预填（主实验） | Step 20 预填 |
| --- | ---: | ---: | ---: | ---: |
| test 格式通过率 | 30.0% | 31.2% | 90.0% | 88.8% |
| test 完全匹配率 | 30.0% | 30.0% | 60.0% | 61.4% |
| BFCL Non-Live AST 平均 | 54.8% | 55.0% | 90.6% | 90.5% |
| BFCL irrelevance | 87.1% | 86.7% | 82.5% | 86.2% |
| BFCL 平均生成长度（token） | 278 | 283 | 147 | 218 |

![预填 <think> 与不预填在 test 和 BFCL 上的准确率与平均生成长度对比](<./images/prefill_ablation.png>)

- 不预填时，Base 在 test 和 BFCL 上的全部输出都主动以 `<think>` 开头，"写出 `<think>`"对 Qwen3.5 不构成障碍。
- 工具调用准确率两边基本一致：test 的 70 条工具调用样本中，两边都答对 41 条，只有不预填版答对 1 条，只有预填版答对 2 条；BFCL 的 AST 平均也只差 0.1 个百分点。
- 预填版训练后思考更长，BFCL 平均生成长度是 218 token，不预填版是 147；irrelevance 准确率预填版是 86.2%，不预填版是 82.5%（240 题中只有预填版答对 10 题，只有不预填版答对 1 题），不预填版多出来的错误几乎都是在不该调用工具时调用了工具。由于两种设置各只训练了一次，这一差距也可能来自训练的随机性。

经过对比，预填与否不影响工具调用准确率；在这次实验中，虽然预填会让思考保持得更长，irrelevance 也更好，但主实验仍选择与官方保持一致。

### 花费

所有花费都来自 PyTRIO 控制台的按小时账单，耗时取自 SwanLab 记录的开始和结束时间。

| 项目 | 规模 | 耗时 | 花费 |
| --- | --- | ---: | ---: |
| 20 步训练 + Base 在 test 上的评测（主实验：不预填 `<think>`，换行归一化） | 20 步 × 32 题 × 4 采样；80 条 | 训练约 12 分钟 | ¥7.72 |
| Step 10 / Step 20 在 test 上的评测 + BFCL Non-Live 评测 × 3（主实验） | 80 条 × 2；1240 题 × 3 | — | ¥7.17 |
| 2 步冒烟（主实验设置） | 2 步 × 4 题 × 4 采样 | 约 1 分钟 | ¥0.15 |
| 20 步训练（消融：预填 `<think>`） | 20 步 × 32 题 × 4 采样 | 约 26 分钟 | ¥7.90 |
| Step 10 / Step 20 在 test 上的评测（消融） | 80 条 × 2 | — | ¥0.33 |
| BFCL Non-Live 评测 × 3（消融） | 1240 题 × 3 | — | ¥7.69 |
| 20 步训练（官方严格格式，对照组） | 20 步 × 32 题 × 4 采样 | 约 17 分钟 | ¥9.63 |
| 2 步冒烟（消融设置） | 2 步 × 4 题 × 4 采样 | 约 1 分钟 | ¥0.15 |
| Base 评测、`<think>` 处理方案对比、2 步冒烟（前期调试） | 80 条 test × 若干次 | — | ¥0.58 |

账单按小时汇总，同一小时内的任务无法再拆开，所以主实验的训练和 Base 评测合在一行，Step 10 / Step 20 评测和 BFCL 评测合在一行。主实验的训练和全部评测合计 ¥14.89（不含冒烟）。一次 20 步训练约 ¥7.5～10，约合每步 ¥0.4～0.5。按这个价格，200 步正式训练约 ¥80～100；如果把组大小从 4 改成 8，采样和训练的 token 都会翻倍，花费也大约翻倍。

## 训练时最应该看哪些指标？

| 指标 | 它在回答什么问题？ |
| --- | --- |
| `reward/mean` | 总奖励是否上升？ |
| `reward/format_pass_rate` | 模型是否学会了要求的输出格式（尤其是只写一个 `<tool_call>` 块、调用工具后不再编造 `<response>`）？ |
| `reward/correct` | 工具名、参数名、参数值是否越来越准？ |
| `reward/exact_match` | 有多少回复完全正确？ |
| `train/degenerate_group_rate` | 多少题目没有组内训练信号？ |
| `rollout/gen_len` | 思考是否变长或变短？论文发现鼓励长思考有害 |
| `rollout/truncated_rate` | 是否有回复被 `max_tokens` 截断？ |

## 这次复现有哪些边界？

第一，模型换成了 Qwen3.5-4B，微调方式是 LoRA，每步题数只有官方的 1/16，所以绝对数字不能和论文表格比较。

第二，跨分布评测只覆盖了 BFCL v4 的 Non-Live 子集（1240 题），没有测 Live、Multi-turn 和 API-Bank、Bamboogle。打分用的是自实现的 AST 检查（[`bfcl_checker.py`](./bfcl_checker.py)），不是官方排行榜流程，所以分数不能和论文或排行榜直接比较。

第三，只跑了一次训练，没有多随机种子。

## 小结

ToolRL 没有改动 GRPO 本身，而是把工具调用的奖励拆成格式奖励和正确性奖励，正确性又细分到工具名、参数名和参数值三个层级，让模型在同题多条采样之间比较谁调用得更准。本文在 PyTRIO 上用 Qwen3.5-4B 和 LoRA 复现，prompt 形态与官方一致（`<think>` 由模型自己写出），奖励函数逐行移植自官方代码，只在打分前把 Qwen3.5 习惯写的 `</think>` 双换行归一成单换行。

20 步训练后，test 集的格式通过率和完全匹配率明显上升，BFCL Non-Live 的 AST 平均分也随之提高，但提升主要来自 parallel 类别：模型学会了把多个调用写进一个 `<tool_call>` 块，选函数、填参数的能力本身变化不大。同时，模型变得倾向于一律调用工具：test 中只该回复的样本格式通过率仍然很低，BFCL 的 irrelevance 也从 87.1% 降到 82.5%。单次训练、80 条 test 和自实现的 BFCL 打分还不足以说明稳定收益；如果要跑更长的训练，建议把组大小从 4 改成 8，以减少没有训练信号的退化组。

## 参考资料

### 论文与官方实现

1. Cheng Qian et al. [ToolRL: Reward is All Tool Learning Needs](https://arxiv.org/abs/2504.13958), 2025.
2. [qiancheng0/ToolRL](https://github.com/qiancheng0/ToolRL)

### 数据与模型

1. [ToolRL rlla_4k 数据](https://github.com/qiancheng0/ToolRL/tree/main/dataset)
2. [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)

### 本文实现

1. [ToolRL PyTRIO 完整代码](https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/toolrl)
2. [PyTRIO 文档](https://docs.pytrio.cn/)
3. [SwanLab 文档](https://docs.swanlab.cn/)
