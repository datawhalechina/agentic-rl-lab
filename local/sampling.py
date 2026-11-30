# 用本地 HF 模型执行采样与教师打分。
#
# 这里保留 rollout 使用的输入和返回值形状；优化器、损失、更新次序仍由
# 章节代码直接编写。

from __future__ import annotations

import asyncio
import threading
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import pytrio as trio
import torch
from transformers import AutoProcessor, GenerationConfig

from local.batched_generation import generate_batched
from local.generation_batch import (
    add_generation_batch_args as add_generation_batch_args,
    bind_generation_batch,
    generation_batch_plan,
)
from local.multimodal import model_input_to_hf
from local.torch_runtime import _hidden_and_head, aligned_token_logprobs


def runtime_generation_batch(args, target, properties=None):
    """返回运行时批容量、选择原因和可选的填充后提示 token 预算。

    只调整 CUDA 的默认容量。显存至少 70 GiB 的 A100 沿用章节容量。
    其他设备将上限降到 4（至少 40 GiB）或 2（更少或未知）。
    """
    capacity = args.generation_physical_batch_size
    reason = args.generation_batch_reason
    if reason != "chapter_capacity_and_logical_ready" or not str(target).startswith("cuda"):
        return capacity, reason, None
    profile = getattr(properties, "name", "unknown")
    memory = getattr(properties, "total_memory", 0)
    a100 = "A100" in profile.upper() and memory >= 70 * 2**30
    if a100:
        prompt_budget = (
            8 * 10528 if getattr(args, "chapter", None) == "agentopsd" else None
        )
        return capacity, "verified_A100_capacity", prompt_budget
    conservative = min(capacity, 4 if memory >= 40 * 2**30 else 2)
    return conservative, "unverified_device_conservative_capacity", None


@dataclass
class _Completed:
    value: Any

    def result(self, timeout=None):
        """返回已完成的值；timeout 为兼容参数，不影响结果。"""
        return self.value


def _physical_text_batches(prompt_tokens, group_seeds, num_samples, capacity, pad_id, device, max_padded_prompt_tokens=None):
    """按请求顺序展开回答，逐批产出首行索引、所属组、种子、左填充 token 和掩码。

    提供预算时，按整批填充后的 token 数缩小批次，但不为满足预算把多条拆成单条。
    """
    total = len(prompt_tokens) * num_samples
    first = 0
    while first < total:
        count = min(capacity, total - first)
        if max_padded_prompt_tokens is not None:
            while count > 2 and count * max(len(prompt_tokens[i // num_samples]) for i in range(first, first + count)) > max_padded_prompt_tokens:
                count = max(2, count // 2)
            if count * max(len(prompt_tokens[i // num_samples]) for i in range(first, first + count)) > max_padded_prompt_tokens:
                raise ValueError("填充后的提示超出 token 预算，不允许静默退化为 B1")
        indices = range(first, first + count)
        group_indices = [index // num_samples for index in indices]
        row_seeds = None if group_seeds[0] is None else [
            int(group_seeds[group]) * num_samples + index % num_samples
            for group, index in zip(group_indices, indices, strict=True)
        ]
        rows = [prompt_tokens[group] for group in group_indices]
        width = max(map(len, rows))
        left = [width - len(ids) for ids in rows]
        batch_inputs = torch.tensor(
            [[pad_id] * pad + ids for pad, ids in zip(left, rows, strict=True)], device=device,
        )
        batch_mask = torch.tensor(
            [[0] * pad + [1] * len(ids) for pad, ids in zip(left, rows, strict=True)], device=device,
        )
        yield first, group_indices, row_seeds, batch_inputs, batch_mask
        first += count


class TorchSampler:
    """一个策略快照的采样器；同一轮采样完成后，章节才更新模型。"""

    def __init__(
        self,
        model,
        tokenizer,
        device=None,
        logprob_chunk_size=64,
        processor=None,
        generation_physical_batch_size=None,
        *,
        generation_batch_reason=None,
        max_padded_prompt_tokens=None,
        batch_shared_image_prompt=False,
    ):
        """保存模型与生成配置，建立模型锁和异步请求队列。"""
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or next(model.parameters()).device
        self.logprob_chunk_size = logprob_chunk_size
        self.processor = processor
        size, reason = generation_batch_plan(device=self.device, requested=generation_physical_batch_size)
        self.generation_physical_batch_size = size
        self.generation_batch_reason = generation_batch_reason or reason
        self.max_padded_prompt_tokens = max_padded_prompt_tokens
        self.batch_shared_image_prompt = batch_shared_image_prompt
        self._pending_by_loop = {}
        self.task_id = "local-step-0"
        self._lock = threading.RLock()

    def get_tokenizer(self):
        """返回采样器使用的 tokenizer。"""
        return self.tokenizer

    def _inputs(self, prompt):
        """将文本或图文 prompt 转为模型输入。文本 prompt 为空时抛出异常。"""
        if getattr(prompt, "has_images", False):
            if self.processor is None:
                self.processor = AutoProcessor.from_pretrained(
                    self.model.config._name_or_path,
                    revision=getattr(self.model.config, "_commit_hash", None),
                )
            return model_input_to_hf(
                prompt, self.tokenizer, self.processor, self.device
            )
        ids = prompt.to_ints() if hasattr(prompt, "to_ints") else list(prompt)
        if not ids:
            raise ValueError("采样 prompt 不能为空")
        values = torch.tensor([ids], dtype=torch.long, device=self.device)
        return {"input_ids": values, "attention_mask": torch.ones_like(values)}

    def _prompt_scores(self, inputs, topk=0):
        """返回逐输入 token 的 logprob，以及可选的前 topk 个候选及其 logprob。

        首个 token 没有前文，对应位置为 None。未请求候选时，第二项为空列表。
        """
        ids = inputs["input_ids"][0]
        length = int(ids.numel())
        if length == 1:
            return [None], [None] if topk else []
        with torch.no_grad():
            hidden, head = _hidden_and_head(self.model, inputs)
            logprobs = [None]
            selected_logprobs = []
            candidates = [None] if topk else []
            for start in range(0, length - 1, self.logprob_chunk_size):
                end = min(start + self.logprob_chunk_size, length - 1)
                features = hidden[0, start:end]
                logits = (head(features) if head is not None else features).float()
                scores = torch.log_softmax(logits, dim=-1)
                labels = ids[start + 1 : end + 1].to(scores.device)
                selected_logprobs.append(
                    scores.gather(-1, labels[:, None]).squeeze(-1)
                )
                if topk:
                    values, tokens = torch.topk(
                        scores, min(topk, scores.shape[-1]), dim=-1
                    )
                    candidates.extend(
                        [
                            list(zip(row_ids, row_values))
                            for row_ids, row_values in zip(
                                tokens.tolist(), values.tolist(), strict=True
                            )
                        ]
                    )
            logprobs.extend(torch.cat(selected_logprobs).cpu().tolist())
        return logprobs, candidates

    def completion_logprobs(self, prompt, completion_start):
        """对完整输入中的回答 token 逐一打分，不生成新 token。

        completion_start 是首个回答 token 的零基索引，须大于 0 且小于输入长度。
        用返回对象的 .result() 取得按回答顺序排列的 logprob 列表。
        """
        with self._lock:
            was_training = self.model.training
            self.model.eval()
            try:
                inputs = self._inputs(prompt)
                ids = inputs["input_ids"][0]
                length = int(ids.numel())
                if not 1 <= completion_start < length:
                    raise ValueError("completion 起点必须位于实际输入 token 区间")
                with torch.no_grad():
                    hidden, head = _hidden_and_head(self.model, inputs)
                    selected_logprobs = []
                    # 前一位置的输出用于预测当前 token。
                    for start in range(
                        completion_start - 1, length - 1, self.logprob_chunk_size
                    ):
                        end = min(start + self.logprob_chunk_size, length - 1)
                        features = hidden[0, start:end]
                        logits = (head(features) if head is not None else features).float()
                        scores = torch.log_softmax(logits, dim=-1)
                        labels = ids[start + 1 : end + 1].to(scores.device)
                        selected_logprobs.append(
                            scores.gather(-1, labels[:, None]).squeeze(-1)
                        )
                    values = torch.cat(selected_logprobs).cpu().tolist()
                return _Completed(values)
            finally:
                self.model.train(was_training)

    local_completion_logprobs = completion_logprobs

    async def local_completion_logprobs_async(self, prompt, completion_start):
        """异步接口返回从指定位置起的回答 token 对数概率列表。"""
        return self.completion_logprobs(prompt, completion_start).result()

    def _score_generated(self, inputs, prompt_ids, tokens, *, score_completion):
        """按原模型分布重算回答 token 对数概率；不要求打分时返回空列表。"""
        if not score_completion:
            return []
        values = []
        if tokens:
            score_inputs = dict(inputs)
            aligned_ids = prompt_ids + tokens[:-1]
            score_inputs["input_ids"] = torch.tensor([aligned_ids], device=self.device)
            score_inputs["attention_mask"] = torch.ones_like(score_inputs["input_ids"])
            if "mm_token_type_ids" in inputs:
                score_inputs["mm_token_type_ids"] = torch.cat(
                    (
                        inputs["mm_token_type_ids"],
                        inputs["mm_token_type_ids"].new_zeros((1, len(tokens) - 1)),
                    ),
                    dim=-1,
                )
            start = len(prompt_ids) - 1
            with torch.no_grad():
                values = aligned_token_logprobs(
                    self.model, aligned_ids, [0] * start + tokens,
                    positions=range(start, start + len(tokens)),
                    model_inputs=score_inputs, chunk_size=self.logprob_chunk_size,
                ).cpu().tolist()
        return values

    def _sample_serial(
        self,
        prompt,
        num_samples,
        sampling_params,
        include_prompt_logprobs=False,
        topk_prompt_logprobs=0,
        *,
        score_completion=True,
    ):
        """逐条生成回答并按需打分，完成后恢复模型原有训练状态。"""
        if num_samples < 1:
            raise ValueError("num_samples 必须为正")
        if sampling_params.max_tokens is None or sampling_params.max_tokens < 0:
            raise ValueError("本地采样需要非负 max_tokens")
        inputs = self._inputs(prompt)
        prompt_ids = inputs["input_ids"][0].tolist()
        stops = sampling_params.stop
        stop_strings = []
        eos = getattr(
            getattr(self.model, "generation_config", None), "eos_token_id", None
        )
        if eos is None:
            eos = self.tokenizer.eos_token_id
        if isinstance(stops, str):
            stop_strings = [stops]
        elif stops:
            if all(isinstance(value, int) for value in stops):
                eos = list(stops)
            elif all(isinstance(value, str) for value in stops):
                stop_strings = list(stops)
            else:
                raise TypeError("stop 需要同类型的 token ID 或字符串")
        eos_ids = [eos] if isinstance(eos, int) else list(eos or [])
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = eos_ids[0] if eos_ids else 0
        options = dict(
            max_new_tokens=max(sampling_params.max_tokens, 1),
            do_sample=sampling_params.temperature > 0,
            num_beams=1,
            num_return_sequences=1,
            repetition_penalty=1.0,
            encoder_repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            min_new_tokens=0,
            eos_token_id=eos,
            pad_token_id=pad_id,
            use_cache=True,
            return_dict_in_generate=False,
        )
        if sampling_params.temperature > 0:
            options.update(
                temperature=sampling_params.temperature,
                top_p=sampling_params.top_p,
                top_k=max(sampling_params.top_k, 0),
                # Transformers 5 会从模型 generation_config 补齐 None 值。
                # 显式关闭 ``sampling_params`` 没有要求的其他过滤器。
                min_p=0.0,
                typical_p=1.0,
                epsilon_cutoff=0.0,
                eta_cutoff=0.0,
            )
        if stop_strings:
            options["stop_strings"] = stop_strings
        sequences = []
        was_training = self.model.training
        self.model.eval()
        try:
            for index in range(num_samples):
                target = torch.device(self.device)
                cuda_devices = (
                    [
                        (
                            target.index
                            if target.index is not None
                            else torch.cuda.current_device()
                        )
                    ]
                    if target.type == "cuda"
                    else []
                )
                seeded = sampling_params.seed is not None
                with (
                    torch.random.fork_rng(devices=cuda_devices)
                    if seeded
                    else nullcontext()
                ):
                    if seeded:
                        seed = int(sampling_params.seed) * num_samples + index
                        torch.random.default_generator.manual_seed(seed)
                        for device in cuda_devices:
                            torch.cuda.default_generators[device].manual_seed(seed)
                    with torch.no_grad():
                        if sampling_params.max_tokens:
                            generated = self.model.generate(
                                **inputs,
                                generation_config=GenerationConfig(**options),
                                **(
                                    {"tokenizer": self.tokenizer}
                                    if stop_strings
                                    else {}
                                ),
                            )
                            tokens = generated[0, len(prompt_ids) :].tolist()
                        else:
                            tokens = []
                        logprobs = self._score_generated(
                            inputs, prompt_ids, tokens, score_completion=score_completion,
                        )
                text = self.tokenizer.decode(tokens, skip_special_tokens=False)
                stopped = bool(tokens and tokens[-1] in eos_ids) or any(
                    value in text for value in stop_strings
                )
                sequences.append(
                    trio.types.SampleSequence(
                        tokens=tokens,
                        logprobs=logprobs,
                        text=text,
                        stop_reason="stop" if stopped else "length",
                    )
                )
            prompt_logprobs, topk = (
                self._prompt_scores(inputs, topk_prompt_logprobs)
                if include_prompt_logprobs or topk_prompt_logprobs
                else ([], [])
            )
            return trio.types.SampleResponse(
                sequences=sequences,
                prompt_logprobs=prompt_logprobs,
                topk_prompt_logprobs=topk,
                input_tokens=len(prompt_ids),
                output_tokens=sum(len(sequence.tokens) for sequence in sequences),
            )
        finally:
            self.model.train(was_training)

    def _sample_batched(
        self,
        prompt,
        num_samples,
        sampling_params,
        include_prompt_logprobs=False,
        topk_prompt_logprobs=0,
        *,
        score_completion=True,
    ):
        """批量生成单个 prompt 的回答；零长度回答转到串行路径。"""
        if sampling_params.max_tokens == 0:
            return self._sample_serial(
                prompt, num_samples, sampling_params,
                include_prompt_logprobs, topk_prompt_logprobs,
                score_completion=score_completion,
            )
        return self._sample_batched_groups(
            [prompt], num_samples, sampling_params,
            include_prompt_logprobs, topk_prompt_logprobs,
            score_completion=score_completion,
        )[0]

    def sample_batched_groups(self, prompts, num_samples, sampling_params, *, group_seeds, score_completion=True):
        """持锁为每条提示生成 num_samples 条回答，按提示顺序返回。

        使用显式种子时，每条提示对应一个种子，各回答由该种子与回答序号派生。
        """
        with self._lock:
            return self._sample_batched_groups(
                prompts, num_samples, sampling_params, group_seeds=group_seeds,
                score_completion=score_completion,
            )

    def _sample_batched_groups(
        self,
        prompts,
        num_samples,
        sampling_params,
        include_prompt_logprobs=False,
        topk_prompt_logprobs=0,
        *,
        group_seeds=None,
        score_completion=True,
    ):
        """将兼容的文本请求或单个图文请求分批生成，按请求顺序返回结果。"""
        if num_samples < 1:
            raise ValueError("num_samples 必须为正")
        if sampling_params.max_tokens is None or sampling_params.max_tokens < 1:
            raise ValueError("批量生成需要正数 max_tokens")
        if not prompts:
            return []
        if group_seeds is None:
            group_seeds = [sampling_params.seed] * len(prompts)
        if len(group_seeds) != len(prompts):
            raise ValueError("group_seeds 必须与原请求等长")
        seeded = group_seeds[0] is not None
        if any((seed is not None) != seeded for seed in group_seeds):
            raise ValueError("不能混合原全局随机流与显式逐请求 seed")
        prompt_rows = [self._inputs(prompt) for prompt in prompts]
        shared_image = self.batch_shared_image_prompt and len(prompt_rows) == 1 and set(prompt_rows[0]) == {
            "input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids"}
        if not shared_image and any(set(inputs) != {"input_ids", "attention_mask"} or inputs["input_ids"].shape[0] != 1
               for inputs in prompt_rows):
            raise ValueError("批量生成仅支持独立纯文本请求或同一图文请求的多个回答")
        prompt_tokens = [inputs["input_ids"][0].tolist() for inputs in prompt_rows]
        stops = sampling_params.stop
        stop_strings = []
        eos = getattr(
            getattr(self.model, "generation_config", None), "eos_token_id", None
        )
        if eos is None:
            eos = self.tokenizer.eos_token_id
        if isinstance(stops, str):
            stop_strings = [stops]
        elif stops:
            if all(isinstance(value, int) for value in stops):
                eos = list(stops)
            elif all(isinstance(value, str) for value in stops):
                stop_strings = list(stops)
            else:
                raise TypeError("stop 需要同类型的 token ID 或字符串")
        eos_ids = [eos] if isinstance(eos, int) else list(eos or [])
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = eos_ids[0] if eos_ids else 0
        options = dict(
            max_new_tokens=sampling_params.max_tokens,
            do_sample=sampling_params.temperature > 0,
            num_beams=1,
            num_return_sequences=1,
            repetition_penalty=1.0,
            encoder_repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            min_new_tokens=0,
            eos_token_id=eos,
            pad_token_id=pad_id,
            use_cache=True,
            return_dict_in_generate=True,
        )
        if sampling_params.temperature > 0:
            options.update(
                temperature=sampling_params.temperature,
                top_p=sampling_params.top_p,
                top_k=max(sampling_params.top_k, 0),
                min_p=0.0,
                typical_p=1.0,
                epsilon_cutoff=0.0,
                eta_cutoff=0.0,
            )
        if stop_strings:
            options["stop_strings"] = stop_strings

        target = torch.device(self.device)
        cuda_devices = (
            [target.index if target.index is not None else torch.cuda.current_device()]
            if target.type == "cuda"
            else []
        )
        rows = []
        was_training = self.model.training
        self.model.eval()
        try:
            if shared_image:
                def image_batches():
                    """按物理批容量切分同一图文请求的回答及对应种子。"""
                    for first in range(0, num_samples, self.generation_physical_batch_size):
                        count = min(self.generation_physical_batch_size, num_samples-first)
                        seeds = [int(group_seeds[0])*num_samples+first+i for i in range(count)] if seeded else None
                        yield first, [0]*count, seeds, None, None
                physical = image_batches()
            else:
                physical = _physical_text_batches(
                    prompt_tokens, group_seeds, num_samples, self.generation_physical_batch_size, pad_id, target,
                    max_padded_prompt_tokens=self.max_padded_prompt_tokens,
                )
            for first, group_indices, row_seeds, batch_inputs, batch_mask in physical:
                count = len(group_indices)
                with (torch.random.fork_rng(devices=cuda_devices) if seeded else nullcontext()):
                    generation_inputs = prompt_rows[0] if shared_image else {"input_ids": batch_inputs, "attention_mask": batch_mask}
                    generated = generate_batched(
                        self.model,
                        **generation_inputs,
                        row_seeds=row_seeds,
                        shared_image_batch_size=count if shared_image else None,
                        return_raw_logprobs=False,
                        generation_config=GenerationConfig(**options),
                        tokenizer=self.tokenizer if stop_strings else None,
                    )
                if (
                    generated.sequences is None
                    or generated.completion_lengths is None
                    or generated.prompt_width is None
                ):
                    raise RuntimeError("批量生成没有返回受核对的序列长度和 prompt 宽度")
                lengths = generated.completion_lengths.tolist()
                if len(lengths) != count:
                    raise RuntimeError("批量生成返回的回答数与请求不一致")
                for local_index, length in enumerate(lengths):
                    if length < 1:
                        raise RuntimeError("批量生成返回空 completion")
                    tokens = generated.sequences[
                        local_index,
                        generated.prompt_width : generated.prompt_width + length,
                    ].tolist()
                    rows.append((first + local_index, tokens))
                del generated

            grouped_sequences = [[] for _ in prompts]
            for index, tokens in rows:
                group_index, _ = divmod(index, num_samples)
                prompt_ids = prompt_tokens[group_index]
                inputs = prompt_rows[group_index]
                logprobs = self._score_generated(
                    inputs, prompt_ids, tokens, score_completion=score_completion,
                )
                text = self.tokenizer.decode(tokens, skip_special_tokens=False)
                stopped = bool(tokens and tokens[-1] in eos_ids) or any(
                    value in text for value in stop_strings
                )
                grouped_sequences[group_index].append(
                    trio.types.SampleSequence(
                        tokens=tokens,
                        logprobs=logprobs,
                        text=text,
                        stop_reason="stop" if stopped else "length",
                    )
                )
            responses = []
            for inputs, ids, sequences in zip(prompt_rows, prompt_tokens, grouped_sequences, strict=True):
                prompt_logprobs, topk = (
                    self._prompt_scores(inputs, topk_prompt_logprobs)
                    if include_prompt_logprobs or topk_prompt_logprobs
                    else ([], [])
                )
                responses.append(trio.types.SampleResponse(
                    sequences=sequences,
                    prompt_logprobs=prompt_logprobs,
                    topk_prompt_logprobs=topk,
                    input_tokens=len(ids),
                    output_tokens=sum(len(sequence.tokens) for sequence in sequences),
                ))
            return responses
        finally:
            self.model.train(was_training)

    def _sample(
        self,
        prompt,
        num_samples,
        sampling_params,
        include_prompt_logprobs=False,
        topk_prompt_logprobs=0,
        *,
        score_completion=True,
    ):
        """按模型、输入和配置选择串行或批量采样。"""
        reason = self._serial_generation_reason(prompt, sampling_params, num_samples)
        if reason is not None:
            return self._sample_serial(
                prompt,
                num_samples,
                sampling_params,
                include_prompt_logprobs,
                topk_prompt_logprobs,
                score_completion=score_completion,
            )
        return self._sample_batched(
            prompt,
            num_samples,
            sampling_params,
            include_prompt_logprobs,
            topk_prompt_logprobs,
            score_completion=score_completion,
        )

    def sample(
        self,
        prompt,
        num_samples,
        sampling_params,
        include_prompt_logprobs=False,
        topk_prompt_logprobs=0,
        return_text=False,
        *,
        score_completion=True,
    ):
        """持锁采样，返回可通过 result() 读取的已完成结果。"""
        with self._lock:
            return _Completed(
                self._sample(
                    prompt,
                    num_samples,
                    sampling_params,
                    include_prompt_logprobs,
                    topk_prompt_logprobs,
                    score_completion=score_completion,
                )
            )

    def _serial_generation_reason(self, prompt, sampling_params, num_samples):
        """返回须串行生成的原因；支持批量生成时返回 None。"""
        if sampling_params.max_tokens == 0:
            return "score_only_zero_completion"
        if self.generation_physical_batch_size == 1:
            return self.generation_batch_reason
        if getattr(prompt, "has_images", False):
            if self.batch_shared_image_prompt and getattr(self.model.config, "model_type", None) == "qwen3_5" and num_samples > 1:
                return None
            return "independent_image_history_not_verified" if num_samples == 1 else "shared_image_route_not_enabled"
        if getattr(self.model.config, "model_type", None) not in ("qwen3_5", "qwen3_5_text"):
            return "model_not_supported_by_verified_text_decoder"
        return None

    async def sample_async(
        self, prompt, num_samples, sampling_params, include_prompt_logprobs=False,
        topk_prompt_logprobs=0, return_text=False, *, score_completion=True,
    ):
        """按提交顺序合并同一事件循环中相邻且兼容的文本请求。

        合批要求生成和打分选项相同，且显式种子的有无一致。
        图文请求或须串行执行的请求先处理待采样队列，再单独执行。
        """
        if getattr(prompt, "has_images", False) or self._serial_generation_reason(prompt, sampling_params, num_samples) is not None:
            # 不把无关的多模态历史合并进同一份打包的视觉缓存。
            loop = asyncio.get_running_loop()
            if loop in self._pending_by_loop:
                self._flush_async_generation(loop)
            return self.sample(prompt, num_samples, sampling_params, include_prompt_logprobs,
                               topk_prompt_logprobs, return_text, score_completion=score_completion).result()
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        key = (num_samples, sampling_params.model_dump_json(exclude={"seed"}),
               sampling_params.seed is not None, include_prompt_logprobs, topk_prompt_logprobs, score_completion)
        request = (key, prompt, sampling_params, future)
        with self._lock:
            queue = self._pending_by_loop.setdefault(loop, [])
            queue.append(request)
            if len(queue) == 1:
                loop.call_soon(self._flush_async_generation, loop)
        return await future

    def _flush_async_generation(self, loop):
        """按提交顺序合并相邻兼容请求，并将结果或异常交给各 future。"""
        with self._lock:
            pending = self._pending_by_loop.pop(loop, [])
            queue = [request for request in pending if not request[3].cancelled()]
            # 不重排选项不一致的无种子请求，也不改动它们的选项。
            while queue:
                key = queue[0][0]
                end = 1
                while end < len(queue) and queue[end][0] == key:
                    end += 1
                group, queue = queue[:end], queue[end:]
                count, _, _, include_prompt, topk_prompt, score_completion = key
                try:
                    responses = self._sample_batched_groups(
                        [x[1] for x in group], count, group[0][2], include_prompt, topk_prompt,
                        group_seeds=[x[2].seed for x in group], score_completion=score_completion)
                    for request, response in zip(group, responses, strict=True):
                        if not request[3].done():
                            request[3].set_result(response)
                except Exception as exc:
                    for request in group:
                        if not request[3].done():
                            request[3].set_exception(exc)

    def compute_logprobs(self, prompt):
        """持锁计算输入各 token 的对数概率，并恢复模型训练状态。"""
        with self._lock:
            was_training = self.model.training
            self.model.eval()
            try:
                values, _ = self._prompt_scores(self._inputs(prompt))
                return _Completed(values)
            finally:
                self.model.train(was_training)

    async def compute_logprobs_async(self, prompt):
        """异步接口返回输入各 token 的对数概率列表。"""
        return self.compute_logprobs(prompt).result()

    async def local_action_logprobs_async(self, prompt, positions):
        """以完整序列为上下文，按顺序返回指定 token 的 logprob。

        positions 是展开后的输入中严格递增的零基索引。首个 token 没有前文，
        不可指定索引 0。空索引列表返回空结果。
        """
        if not positions:
            return []
        with self._lock:
            was_training = self.model.training
            self.model.eval()
            try:
                inputs = self._inputs(prompt)
                ids = inputs["input_ids"][0]
                if (
                    positions[0] < 1
                    or positions[-1] >= ids.numel()
                    or any(a >= b for a, b in zip(positions, positions[1:]))
                ):
                    raise ValueError("action target positions 必须递增且位于 [1, input length)")
                targets = torch.as_tensor(positions, dtype=torch.long, device=ids.device)
                with torch.no_grad():
                    hidden, head = _hidden_and_head(self.model, inputs)
                    scores = []
                    for chunk in targets.split(self.logprob_chunk_size):
                        features = hidden[0].index_select(0, (chunk - 1).to(hidden.device))
                        logits = (head(features) if head is not None else features).float()
                        labels = ids.index_select(0, chunk).to(logits.device)
                        scores.append(
                            torch.log_softmax(logits, dim=-1)
                            .gather(-1, labels[:, None])
                            .squeeze(-1)
                        )
                    result = torch.cat(scores).cpu().tolist()
                return result
            finally:
                self.model.train(was_training)


def make_torch_sampler(model, tokenizer, args, *, processor=None, role="student", device=None):
    """每章只解析一次生成物理批容量；只做教师打分时固定为 1。"""
    bind_generation_batch(args)
    target = args.device if device is None else device
    if role == "student":
        props = torch.cuda.get_device_properties(torch.device(target)) if str(target).startswith("cuda") and torch.cuda.is_available() else None
        size, reason, prompt_budget = runtime_generation_batch(args, target, props)
        args.generation_runtime_capacity = size
        args.generation_runtime_reason = reason
        args.generation_max_padded_prompt_tokens = prompt_budget
    else:
        size, reason, prompt_budget = 1, ("teacher_scoring_only" if role == "teacher" else role), None
    return TorchSampler(model, tokenizer, target, args.logprob_chunk_size, processor=processor,
                        generation_physical_batch_size=size, generation_batch_reason=reason,
                        max_padded_prompt_tokens=prompt_budget,
                        batch_shared_image_prompt=role == "student" and getattr(args, "chapter", None) in ("vision-grpo", "spec-o3"))


class _EvaluationSampler:
    """纯文本评测不读取旧策略的 logprob。"""

    def __init__(self, sampler):
        """包装底层采样器供评测使用。"""
        self.sampler = sampler

    def get_tokenizer(self):
        """返回底层采样器的 tokenizer。"""
        return self.sampler.get_tokenizer()

    async def sample_async(self, *args, **kwargs):
        """调用底层异步采样，并关闭回答 token 打分。"""
        return await self.sampler.sample_async(*args, **kwargs, score_completion=False)


def make_evaluation_sampler(model, tokenizer, args, *, chapter, processor=None):
    """按评测并发和回答数绑定批容量，返回不计算回答概率的采样器。"""
    args.chapter = chapter
    logical = max(getattr(args, "concurrency", 1), getattr(args, "val_n", 1))
    bind_generation_batch(args, chapter, logical_ready=logical)
    return _EvaluationSampler(make_torch_sampler(model, tokenizer, args, processor=processor))
