# 逐 token 解码时记录采样分布中的 logprob，供后续策略更新使用。
# 支持 Transformers 5.6.2 的 Qwen3.5 dense 文本路径和单个图文请求的多回答路径。
# _CONFIG_* 表列出接受的 GenerationConfig 字段与取值，入口拒绝其余配置。

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
import transformers
from transformers.cache_utils import DynamicCache, DynamicLayer, LinearAttentionLayer
from transformers.generation.configuration_utils import GenerationConfig
from transformers.generation.logits_process import (
    EpsilonLogitsWarper,
    EtaLogitsWarper,
    InfNanRemoveLogitsProcessor,
    LogitNormalization,
    LogitsProcessorList,
    MinLengthLogitsProcessor,
    MinNewTokensLengthLogitsProcessor,
    MinPLogitsWarper,
    SuppressTokensLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
    TypicalLogitsWarper,
)
from transformers.generation.stopping_criteria import (
    EosTokenCriteria,
    MaxLengthCriteria,
    StopStringCriteria,
    StoppingCriteriaList,
)
from transformers.utils import ModelOutput


def pad_text_prompts(prompts, pad_token_id, device):
    """左填充非空提示列表，返回指定设备上的 token 和注意力掩码。"""
    width = max(map(len, prompts))
    padding = [width - len(prompt) for prompt in prompts]
    input_ids = torch.tensor(
        [[pad_token_id] * left + prompt for left, prompt in zip(padding, prompts, strict=True)],
        device=device,
    )
    attention_mask = torch.tensor(
        [[0] * left + [1] * len(prompt) for left, prompt in zip(padding, prompts, strict=True)],
        device=device,
    )
    return input_ids, attention_mask


@dataclass
class BatchedGenerationOutput(ModelOutput):
    # 与输入行一一对应；completion_lengths 包含触发停止的 token。
    sequences: torch.LongTensor | None = None
    # 应用 logits 处理器后计算的 logprob；停止后的填充位置为 NaN。
    raw_logprobs: torch.FloatTensor | None = None
    completion_lengths: torch.LongTensor | None = None
    prompt_width: int | None = None
    past_key_values: DynamicCache | None = None


# 只接受已经核对的、逐行无状态的真实 HF processors；长度规则另作校验。
_PROCESSORS = (
    TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper,
    MinPLogitsWarper, TypicalLogitsWarper, EpsilonLogitsWarper,
    EtaLogitsWarper, LogitNormalization, InfNanRemoveLogitsProcessor,
    SuppressTokensLogitsProcessor, MinLengthLogitsProcessor,
    MinNewTokensLengthLogitsProcessor,
)
_CRITERIA = (MaxLengthCriteria, EosTokenCriteria, StopStringCriteria)
_MODEL_KEYS = {"attention_mask", "position_ids", "past_key_values", "use_cache", "logits_to_keep"}
_IMAGE_KEYS = {"pixel_values", "image_grid_thw", "mm_token_type_ids"}
_CONFIG_SUPPORTED = {
    "max_length", "max_new_tokens", "min_length", "min_new_tokens", "do_sample",
    "temperature", "top_k", "top_p", "min_p", "typical_p", "epsilon_cutoff",
    "eta_cutoff", "renormalize_logits", "remove_invalid_values", "suppress_tokens",
    "stop_strings", "pad_token_id", "bos_token_id", "eos_token_id",
    "return_dict_in_generate", "disable_compile",
}
# 这些配置仅允许保持非激活值；不能悄悄接受 beam、辅助模型或新缓存路线。
_CONFIG_NEUTRAL = {
    "early_stopping": (None, False), "num_beams": (1,), "use_cache": (True,),
    "cache_implementation": (None, "dynamic"), "cache_config": (None,),
    "top_h": (None,), "repetition_penalty": (None, 1.0),
    "encoder_repetition_penalty": (None, 1.0), "length_penalty": (None, 1.0),
    "no_repeat_ngram_size": (None, 0), "bad_words_ids": (None,),
    "forced_bos_token_id": (None,), "forced_eos_token_id": (None,),
    "exponential_decay_length_penalty": (None,), "begin_suppress_tokens": (None,),
    "sequence_bias": (None,), "token_healing": (None, False),
    "guidance_scale": (None, 1.0), "watermarking_config": (None,),
    "num_return_sequences": (1,), "output_attentions": (None, False),
    "output_hidden_states": (None, False), "output_scores": (None, False),
    "output_logits": (None, False), "encoder_no_repeat_ngram_size": (None, 0),
    "decoder_start_token_id": (None,), "is_assistant": (None, False),
    "num_assistant_tokens": (None, 20), "num_assistant_tokens_schedule": (None, "constant"),
    "assistant_confidence_threshold": (None, 0.4), "prompt_lookup_num_tokens": (None,),
    "max_matching_ngram_size": (None,), "assistant_early_exit": (None,),
    "assistant_lookbehind": (None, 10), "target_lookbehind": (None, 10),
    "compile_config": (None,), "continuous_batching_config": (None,),
    "low_memory": (None, False), "penalty_alpha": (None,), "dola_layers": (None,),
    "diversity_penalty": (None, 0.0), "num_beam_groups": (None, 1),
    "constraints": (None,), "force_words_ids": (None,), "prefill_chunk_size": (None,),
    "max_time": (None,),
}
_CONFIG_METADATA = {
    "_commit_hash", "_from_model_config", "_original_object_hash", "transformers_version",
    "_bos_token_tensor", "_eos_token_tensor", "_pad_token_tensor", "_decoder_start_token_tensor",
}


def _validate_config(config: GenerationConfig, prompt_width: int | None = None) -> None:
    """校验 Transformers 版本和生成配置，包括依赖提示宽度的长度限制。"""
    if transformers.__version__ != "5.6.2":
        raise RuntimeError("batched_generation 仅核对了 transformers==5.6.2")
    for name, value in vars(config).items():
        if name in _CONFIG_METADATA or name in _CONFIG_SUPPORTED:
            continue
        if name not in _CONFIG_NEUTRAL:
            raise ValueError(f"不支持的 GenerationConfig 字段: {name}")
        if value not in _CONFIG_NEUTRAL[name]:
            raise ValueError(f"batched_generation 不支持激活选项: {name}")
    if config.do_sample not in (True, False):
        raise ValueError("需要 HF 已补齐的 do_sample 配置")
    # 只按每行新增 token 数限制长度，避免左 padding 改变单请求长度语义。
    if type(config.max_new_tokens) is not int or config.max_new_tokens < 1:
        raise ValueError("必须显式设置 max_new_tokens>=1；零长度请求由调用方直接返回空结果")
    if config.min_new_tokens not in (None, 0):
        raise ValueError("当前接口仅支持原采样路径的 min_new_tokens=0")
    allowed_min_lengths = (None, 0) if prompt_width is None else (None, 0, prompt_width)
    if config.min_length not in allowed_min_lengths:
        raise ValueError("不支持非零 min_length；仅允许 HF 从 min_new_tokens=0 推导的 prompt 长度")


def _validate_model(model: Any) -> None:
    """要求模型处于评估模式，且使用支持的 Qwen3.5 解码器。"""
    if model.training:
        raise ValueError("批量生成要求 model.eval()；由调用方持有模型锁并恢复训练状态")
    if model.config.is_encoder_decoder:
        raise ValueError("不支持 encoder-decoder")
    if model.config.model_type not in ("qwen3_5", "qwen3_5_text"):
        raise ValueError("当前模块只支持已核对的 Qwen3.5 dense 文本生成路径")


def _validate_lists(processors: LogitsProcessorList, criteria: StoppingCriteriaList) -> None:
    """拒绝未列入支持范围的 logits 处理器和停止条件。"""
    for processor in processors:
        if type(processor) not in _PROCESSORS:
            raise ValueError(f"不支持的 logits processor: {type(processor).__name__}")
    for criterion in criteria:
        if type(criterion) not in _CRITERIA:
            raise ValueError(f"不支持的 stopping criterion: {type(criterion).__name__}")


def _validate_seeds(row_seeds: Sequence[int] | None, batch_size: int) -> tuple[int, ...] | None:
    """校验逐行种子数量和取值，返回元组；未指定时返回 None。"""
    if row_seeds is None:
        return None
    # 不自动加行号：原请求 seed + sample_index 必须由唯一调用方原样展开。
    if not isinstance(row_seeds, (list, tuple)) or len(row_seeds) != batch_size:
        raise ValueError("row_seeds 必须是与输入行等长的 list/tuple；允许重复 seed")
    seeds = tuple(row_seeds)
    if any(type(seed) is not int or not -(2**63) <= seed < 2**64 for seed in seeds):
        raise ValueError("row_seeds 必须是 torch.Generator.manual_seed 支持的整数")
    return seeds


def _draw_unseeded_tokens(
    raw_logits: torch.Tensor,
    sequences: torch.LongTensor,
    logits_processor: LogitsProcessorList,
    do_sample: bool,
    *,
    return_raw_logprobs: bool = True,
) -> tuple[torch.LongTensor, torch.Tensor | None]:
    """使用设备随机流逐行采样或取最大值，并按需返回过滤后的对数概率。"""
    scores = logits_processor(sequences, raw_logits.clone())
    tokens = (
        torch.multinomial(torch.softmax(scores, dim=-1), num_samples=1)
        if do_sample else torch.argmax(scores, dim=-1, keepdim=True)
    )
    logprobs = (
        torch.log_softmax(scores, dim=-1).gather(-1, tokens).squeeze(-1)
        if return_raw_logprobs else None
    )
    return tokens.squeeze(-1), logprobs


@torch.no_grad()
def generate_batched(
    model: Any,
    inputs: torch.LongTensor | None = None,
    *,
    row_seeds: Sequence[int] | None,
    return_raw_logprobs: bool = True,
    shared_image_batch_size: int | None = None,
    generation_config: GenerationConfig | None = None,
    logits_processor: LogitsProcessorList | None = None,
    stopping_criteria: StoppingCriteriaList | None = None,
    tokenizer: Any = None,
    synced_gpus: bool | None = False,
    streamer: Any = None,
    assistant_model: Any = None,
    assistant_tokenizer: Any = None,
    prefix_allowed_tokens_fn: Any = None,
    negative_prompt_ids: Any = None,
    negative_prompt_attention_mask: Any = None,
    custom_generate: Any = None,
    **kwargs: Any,
) -> BatchedGenerationOutput | torch.LongTensor:
    """校验请求后，通过 Transformers 的 generate 进入批量解码。

    文本请求各占一行。图文模式只接受一个请求，可将它展开为多个回答。
    提供 row_seeds 时，每个展开后的输出行需要一个种子。
    """
    # 集成入口：在 HF 丢弃 Callable 模式参数之前拒绝不支持的请求。
    if synced_gpus not in (False, None):
        raise ValueError("不支持 synced_gpus=True")
    unsupported = {
        "streamer": streamer, "assistant_model": assistant_model,
        "assistant_tokenizer": assistant_tokenizer,
        "prefix_allowed_tokens_fn": prefix_allowed_tokens_fn,
        "negative_prompt_ids": negative_prompt_ids,
        "negative_prompt_attention_mask": negative_prompt_attention_mask,
        "custom_generate": custom_generate,
    }
    if any(value is not None for value in unsupported.values()):
        names = [name for name, value in unsupported.items() if value is not None]
        raise ValueError(f"不支持的 generate 参数: {names}")
    _validate_model(model)
    if inputs is not None and "input_ids" in kwargs:
        raise ValueError("inputs 与 input_ids 不可同时传入")
    input_ids = inputs if inputs is not None else kwargs.pop("input_ids", None)
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
        raise ValueError("需要显式二维 input_ids，不能使用 inputs_embeds 或自动 BOS")
    shared_image = shared_image_batch_size is not None
    if shared_image:
        if type(shared_image_batch_size) is not int or shared_image_batch_size < 1 or model.config.model_type != "qwen3_5" or input_ids.shape[0] != 1:
            raise ValueError("图文合批仅支持一个原生 Qwen3.5 图文请求的多个回答")
        seeds = _validate_seeds(row_seeds, shared_image_batch_size)
    else:
        seeds = _validate_seeds(row_seeds, input_ids.shape[0])
    # HF 会把 hybrid 重写为默认缓存；在它改写前就拒绝未支持的原始请求。
    if "cache_implementation" in kwargs:
        requested_cache = kwargs["cache_implementation"]
    elif generation_config is not None and generation_config.cache_implementation is not None:
        requested_cache = generation_config.cache_implementation
    else:
        requested_cache = model.generation_config.cache_implementation
    if requested_cache not in (None, "dynamic"):
        raise ValueError("仅支持默认/dynamic cache_implementation")
    config, model_kwargs = model._prepare_generation_config(generation_config, **kwargs)
    _validate_config(config)
    unknown = set(model_kwargs) - (_MODEL_KEYS | (_IMAGE_KEYS if shared_image else set()))
    if unknown:
        raise ValueError(f"不支持的模型输入或 generate 参数: {sorted(unknown)}")
    if shared_image:
        if not _IMAGE_KEYS.issubset(model_kwargs) or model_kwargs.get("position_ids") is not None:
            raise ValueError("图文合批需要像素、网格、token 类型与原生位置计算")
        if any(not isinstance(model_kwargs[k], torch.Tensor) or model_kwargs[k].device != input_ids.device for k in _IMAGE_KEYS):
            raise ValueError("图文张量与 token 必须同设备")
        # Qwen3.5 的原生展开会复制打包的视觉 patch 与类型 ID，不只是文本行。
        # 彼此独立的图像仍不能走这条路径。
        input_ids, model_kwargs = model._expand_inputs_for_generation(
            expand_size=shared_image_batch_size, input_ids=input_ids, **model_kwargs)
    processors = LogitsProcessorList(logits_processor or [])
    criteria = StoppingCriteriaList(stopping_criteria or [])
    _validate_lists(processors, criteria)
    # _extract_generation_mode_kwargs 在 Callable 分支整体替换生成参数，传进去的
    # tokenizer 会被丢掉。停止字符串改为直接构造 StopStringCriteria，再用 None
    # 覆盖 stop_strings，防止模型默认值回填。
    generation_overrides = {name: value for name, value in kwargs.items() if name not in model_kwargs}
    generation_overrides["stop_strings"] = None
    if config.stop_strings is not None:
        if tokenizer is None:
            raise ValueError("stop_strings 需要真实 tokenizer")
        string_criteria = StoppingCriteriaList([
            StopStringCriteria(tokenizer=tokenizer, stop_strings=config.stop_strings)
        ])
        criteria = model._merge_criteria_processor_list(string_criteria, criteria)
    return model.generate(
        input_ids=input_ids,
        generation_config=config,
        logits_processor=processors,
        stopping_criteria=criteria,
        custom_generate=partial(batched_decode, shared_image_prompt=True) if shared_image else batched_decode,
        row_seeds=seeds,
        return_raw_logprobs=return_raw_logprobs,
        **generation_overrides,
        **model_kwargs,
    )


@torch.no_grad()
def batched_decode(
    model: Any,
    input_ids: torch.LongTensor,
    logits_processor: LogitsProcessorList,
    stopping_criteria: StoppingCriteriaList,
    generation_config: GenerationConfig,
    synced_gpus: bool = False,
    streamer: Any = None,
    *,
    row_seeds: Sequence[int] | None,
    return_raw_logprobs: bool = True,
    shared_image_prompt: bool = False,
    **model_kwargs: Any,
) -> BatchedGenerationOutput | torch.LongTensor:
    """对左填充的 CUDA 输入逐 token 解码。每行须至少有一个提示 token。

    返回包含提示和回答的序列张量。启用 return_dict_in_generate 时还返回
    各行回答长度，可选返回采样分布的 logprob。长度包含触发停止的
    token。已停止的行用 pad token 补齐，对应的 logprob 为 NaN。
    """
    # 公共 Callable 契约：HF 传入 model、准备好的 input_ids/config/processors/cache。
    # 生产集成必须走 generate_batched，不能绕过外层对被 HF 吞掉参数的检查。
    _validate_model(model)
    if synced_gpus or streamer is not None:
        raise ValueError("不支持同步多卡或 streamer")
    if input_ids.ndim != 2 or input_ids.dtype != torch.long or min(input_ids.shape) < 1:
        raise ValueError("input_ids 必须是非空二维 LongTensor")
    if input_ids.device.type != "cuda":
        raise ValueError("批量解码需要 CUDA 输入；CPU 请使用串行采样")
    batch_size, prompt_width = input_ids.shape
    seeds = _validate_seeds(row_seeds, batch_size)
    _validate_config(generation_config, prompt_width)
    _validate_lists(logits_processor, stopping_criteria)
    if generation_config.stop_strings is not None:
        raise ValueError("stop_strings 请通过 generate_batched 入口准备")
    unknown = set(model_kwargs) - (_MODEL_KEYS | (_IMAGE_KEYS if shared_image_prompt else set()))
    if unknown:
        raise ValueError(f"不支持的已准备模型输入: {sorted(unknown)}")
    if model_kwargs.get("use_cache") is not True:
        raise ValueError("必须使用 use_cache=True")
    if type(model_kwargs.get("logits_to_keep")) is not int or model_kwargs["logits_to_keep"] != 1:
        raise ValueError("必须使用 logits_to_keep=1，禁止保留完整 prompt/vocab logits")
    mask = model_kwargs.get("attention_mask")
    if not isinstance(mask, torch.Tensor) or mask.shape != input_ids.shape or mask.device != input_ids.device:
        raise ValueError("attention_mask 必须与 input_ids 同形状、同设备")
    # 一次性校验左 padding；生成循环不把 token 或概率逐个拉回 CPU。
    valid_mask = ((mask == 0) | (mask == 1)).all() & (mask[:, -1] == 1).all()
    valid_mask = valid_mask & (~((mask[:, :-1] == 1) & (mask[:, 1:] == 0))).all()
    if not bool(valid_mask):
        raise ValueError("仅支持二值左 padding mask，每行至少一个有效 prompt token")
    # 停止字符串必须看到原请求的真实前缀，不能误把左侧 pad 拼进匹配范围。
    left_padding = [prompt_width - length for length in mask.to(torch.long).sum(-1).tolist()]
    max_left_padding = max(left_padding)
    positions = model_kwargs.get("position_ids")
    if positions is not None:
        if not isinstance(positions, torch.Tensor) or positions.device != input_ids.device:
            raise ValueError("position_ids 必须与 input_ids 同设备")
        if positions.ndim not in (2, 3) or positions.shape[-2:] != input_ids.shape:
            raise ValueError("position_ids 仅支持 HF 的 [B,P] 或 [K,B,P]")
    pad_id = generation_config.pad_token_id
    if type(pad_id) is not int or pad_id < 0:
        raise ValueError("需要非负整数 pad_token_id")
    for processor in logits_processor:
        if type(processor) is MinLengthLogitsProcessor and processor.min_length > prompt_width:
            raise ValueError("不支持激活的 MinLengthLogitsProcessor")
        if type(processor) is MinNewTokensLengthLogitsProcessor and processor.min_new_tokens != 0:
            raise ValueError("不支持激活的 MinNewTokensLengthLogitsProcessor")
    max_lengths = [item.max_length for item in stopping_criteria if type(item) is MaxLengthCriteria]
    if max_lengths != [prompt_width + generation_config.max_new_tokens]:
        raise ValueError("需要唯一且与 max_new_tokens 一致的 HF MaxLengthCriteria")

    # 不做逐行 prefill、缓存拼接或连续批处理；确认真实混合缓存尚未使用。
    cache = model_kwargs.get("past_key_values")
    if type(cache) is not DynamicCache or cache.offloading:
        raise ValueError("仅支持 HF 创建的非 offload DynamicCache")
    layer_types = model.config.get_text_config(decoder=True).layer_types
    if len(cache.layers) != len(layer_types):
        raise ValueError("DynamicCache 层数与模型配置不符")
    expected_layers = {"linear_attention": LinearAttentionLayer, "full_attention": DynamicLayer}
    for index, layer_type in enumerate(layer_types):
        if layer_type not in expected_layers or type(cache.layers[index]) is not expected_layers[layer_type]:
            raise ValueError("DynamicCache 层类型与 Qwen3.5 实际配置不符")
        if layer_type == "linear_attention" and cache.has_previous_state(index):
            raise ValueError("不支持已有 recurrent/conv 状态的缓存续跑")
    if cache.get_seq_length() != 0:
        raise ValueError("不支持非空 KV cache；首次 prefill 必须覆盖完整批次")

    generators = (
        [torch.Generator(device=input_ids.device).manual_seed(seed) for seed in seeds]
        if seeds is not None else None
    )
    unfinished = torch.ones(batch_size, dtype=torch.bool, device=input_ids.device)
    active_rows = list(range(batch_size))
    lengths = torch.zeros(batch_size, dtype=torch.long, device=input_ids.device)
    selected_steps = []
    sequences = input_ids
    # _prefill 内部调用模型自己的 prepare_inputs_for_generation，保留 Qwen3.5 位置处理。
    outputs = model._prefill(sequences, generation_config, model_kwargs, is_first_iteration=True)
    for step in range(generation_config.max_new_tokens):
        if step:
            model_inputs = model.prepare_inputs_for_generation(
                sequences, next_sequence_length=1, **model_kwargs
            )
            with model._optimize_model_for_decode():
                outputs = model(**model_inputs, return_dict=True)
        model_kwargs = model._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder=False
        )
        if model_kwargs.get("past_key_values") is not cache:
            raise RuntimeError("模型未原位维护传入的真实 DynamicCache")
        if outputs.logits.ndim != 3 or outputs.logits.shape[:2] != (batch_size, 1):
            raise RuntimeError("logits_to_keep=1 未生效或模型返回的批次形状错误")
        raw_logits = outputs.logits[:, -1, :].to(copy=True, dtype=torch.float32, device=input_ids.device)
        del outputs
        next_tokens = torch.full((batch_size,), pad_id, dtype=torch.long, device=input_ids.device)
        selected = (
            torch.full((batch_size,), float("nan"), dtype=torch.float32, device=input_ids.device)
            if return_raw_logprobs else None
        )
        if generators is None:
            if len(active_rows) == batch_size:
                next_tokens, selected = _draw_unseeded_tokens(
                    raw_logits, sequences, logits_processor, generation_config.do_sample,
                    return_raw_logprobs=return_raw_logprobs,
                )
            else:
                indices = torch.tensor(active_rows, dtype=torch.long, device=input_ids.device)
                tokens, logprobs = _draw_unseeded_tokens(
                    raw_logits.index_select(0, indices),
                    sequences.index_select(0, indices),
                    logits_processor,
                    generation_config.do_sample,
                    return_raw_logprobs=return_raw_logprobs,
                )
                next_tokens.index_copy_(0, indices, tokens)
                if return_raw_logprobs:
                    selected.index_copy_(0, indices, logprobs)
        for row in active_rows if generators is not None else ():
            row_logits = raw_logits[row : row + 1]
            # processors 可原位改值，必须在副本上执行，模型原始 logits 不被改。
            row_scores = logits_processor(sequences[row : row + 1], row_logits.clone())
            if generation_config.do_sample:
                probabilities = torch.softmax(row_scores, dim=-1)
                # 与原单请求 generate 相同的 [1,V] 输入，不能改成 [V] 或一次 [B,V] 抽样。
                token = torch.multinomial(probabilities, num_samples=1, generator=generators[row])
                del probabilities
            else:
                token = torch.argmax(row_scores, dim=-1, keepdim=True)
            next_tokens[row] = token.reshape(())
            if return_raw_logprobs:
                selected[row] = torch.log_softmax(row_scores, dim=-1).gather(-1, token).reshape(())
            del row_logits, row_scores, token
        del raw_logits
        if return_raw_logprobs:
            selected_steps.append(selected)
        lengths += unfinished.to(torch.long)
        sequences = torch.cat((sequences, next_tokens[:, None]), dim=-1)
        done = torch.zeros(batch_size, dtype=torch.bool, device=input_ids.device)
        for criterion in stopping_criteria:
            # StopStringCriteria 只看末尾 maximum_token_len 个 token。窗口里没有
            # 左填充时整批一次检查，否则逐行切片。
            if (type(criterion) is StopStringCriteria
                    and sequences.shape[1] - max_left_padding < criterion.maximum_token_len):
                for row in active_rows:
                    done[row] |= criterion(sequences[row : row + 1, left_padding[row] :], None)[0]
            else:
                done |= criterion(sequences, None)
        unfinished = unfinished & ~done
        # 每步仅一次整批状态同步；结束行不再消耗其 RNG，物理缓存行不压缩/重排。
        active_rows = [index for index, active in enumerate(unfinished.tolist()) if active]
        if not active_rows:
            break
    if generation_config.return_dict_in_generate:
        return BatchedGenerationOutput(
            sequences=sequences,
            raw_logprobs=torch.stack(selected_steps, dim=1) if return_raw_logprobs else None,
            completion_lengths=lengths,
            prompt_width=prompt_width,
            past_key_values=cache,
        )
    return sequences
