"""定义 ToolRL 的单步提示协议。

与 ReTool / Search-R1 不同，ToolRL 训练时不执行工具、也没有多轮 rollout：
官方把多步轨迹拆成单步，对话历史已经拼进 user 消息，模型只需生成"下一步"回复。
工具列表和输出格式（<think> / <tool_call> / <response>）写在每条样本自带的
system prompt 里，所以这里不使用 Qwen 原生的 tools= 参数和 <tool_call> 模板，
而是把 instruction 原样作为 system 消息。

<think> 的处理（Qwen3.5 实测）：
- 官方 ToolRL 基于 Qwen2.5-Instruct，模板里没有 <think>，prompt 以
  "<|im_start|>assistant\\n" 结尾，模型要自己写出 <think>；格式奖励的正则以 ^<think>
  开头，因此也在检查这一点。默认（think_prefill=False）与官方一致。
- Qwen3.5 的模板在 enable_thinking=False 时会在 prompt 末尾插入空的
  "<think>\\n\\n</think>\\n\\n"，模型因此直接输出工具调用，格式奖励恒为 0。
  所以这里用 enable_thinking=False 渲染后删掉这段空思考块，completion 不补任何前缀。
  实测 base model 在这种 prompt 下全部输出都会主动以 <think> 开头。
- Qwen3.5 习惯在 </think> 后写两个换行，而官方格式正则要求恰好一个，
  因此严格格式下 base model 的格式通过率为 0%（归一成单换行后约 30%）。
  第一次 20 步训练保持了严格格式：格式通过率只到 5%，格式奖励失效后
  模型在工具调用后编造 <response> 的比例反而上升。因此改为默认归一化，
  见 reward.py 的 RewardConfig.normalize_think_newline。

消融（think_prefill=True，对应命令行 --think-prefill）：
开启 thinking 渲染，prompt 以 "<think>\\n" 结尾，模型直接续写思考内容；
打分前把 "<think>\\n" 补回 completion 开头。这免掉了"写出 <think>"这项格式要求。
"""

from typing import Any


ASSISTANT_PREFIX = "<think>\n"  # --think-prefill 时 chat template 在 generation prompt 末尾写好的部分
EMPTY_THINK_BLOCK = "<think>\n\n</think>\n\n"  # enable_thinking=False 时模板插入的空思考块
GENERATION_PROMPT = "<|im_start|>assistant\n"


def build_messages(instruction: str, user_input: str) -> list[dict[str, str]]:
    """把一条样本转成 system + user 两条消息。"""
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": user_input},
    ]


def render_prompt(tokenizer: Any, instruction: str, user_input: str, think_prefill: bool = False) -> str:
    """用模型 chat template 渲染生成 prompt 文本。

    think_prefill=False：关闭 thinking 并删掉空思考块，prompt 以 "<|im_start|>assistant\\n" 结尾（默认，与官方一致）。
    think_prefill=True：开启 thinking，prompt 以 "<think>\\n" 结尾（消融）。
    """
    text = tokenizer.apply_chat_template(
        build_messages(instruction, user_input),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=think_prefill,
    )
    if think_prefill:
        if not text.endswith(ASSISTANT_PREFIX):
            raise ValueError(f"chat template 的 generation prompt 不以 <think> 结尾: {text[-40:]!r}")
        return text
    if not text.endswith(GENERATION_PROMPT + EMPTY_THINK_BLOCK):
        raise ValueError(f"chat template 的 generation prompt 不以空思考块结尾: {text[-60:]!r}")
    return text[: -len(EMPTY_THINK_BLOCK)]


def build_prompt(tokenizer: Any, instruction: str, user_input: str, think_prefill: bool = False) -> list[int]:
    """渲染生成 prompt 并编码，返回一维 token 列表。"""
    text = render_prompt(tokenizer, instruction, user_input, think_prefill)
    tokens = [int(token) for token in tokenizer.encode(text, add_special_tokens=False)]
    if not tokens:
        raise ValueError("Prompt tokens are empty")
    return tokens


def stop_sequences(tokenizer: Any) -> list[str]:
    """采样停止符：eos 与 Qwen 的 <|im_end|>，去重并去掉 None。"""
    candidates = [getattr(tokenizer, "eos_token", None), "<|im_end|>"]
    return list(dict.fromkeys(token for token in candidates if token))


def completion_to_response(text: str, tokenizer: Any, think_prefill: bool = False) -> str:
    """把采样文本还原成完整 assistant 回复：去掉末尾停止符；预填模式下补回 prompt 里的 <think>。

    PyTRIO 返回的 text 会带上命中的停止符，
    不去掉的话格式奖励里以 $ 锚定的正则永远匹配不上。
    """
    text = text.rstrip()
    stripped = True
    while stripped:
        stripped = False
        for stop in stop_sequences(tokenizer):
            if text.endswith(stop):
                text = text[: -len(stop)].rstrip()
                stripped = True
    return (ASSISTANT_PREFIX if think_prefill else "") + text
