"""Group rollouts and teacher-forced top-k queries on the same sampler snapshot."""

from dataclasses import dataclass

import pytrio as trio
import torch

from data import build_prompt, get_stop_sequences
from reward import judge


@dataclass
class Sample:
    prompt: list[int]
    tokens: list[int]
    logq: list[float]
    advantage: float
    head_ids: torch.Tensor | None = None
    head_logq: torch.Tensor | None = None


def rollout(sampler, tokenizer, batch, group_size, max_tokens, seed):
    pending = []
    for idx, question, gold in batch:
        prompt = build_prompt(tokenizer, question)
        future = sampler.sample(
            prompt=trio.ModelInput.from_ints(prompt), num_samples=group_size, return_text=True,
            sampling_params=trio.SamplingParams(max_tokens=max_tokens, temperature=1, top_p=1,
                                                stop=get_stop_sequences(tokenizer), seed=seed + idx),
        )
        pending.append((prompt, gold, future))
    samples = []
    correct = generated = degenerate = 0
    for prompt, gold, future in pending:
        seqs = future.result().sequences
        if len(seqs) != group_size:
            raise ValueError("Incomplete rollout group")
        rewards = [judge(s.text if s.text is not None else tokenizer.decode(s.tokens), gold)[1]
                   for s in seqs]
        mean = sum(rewards) / group_size
        correct += sum(rewards)
        generated += sum(len(s.tokens) for s in seqs)
        if mean in (0, 1):
            degenerate += 1
            continue
        for seq, reward in zip(seqs, rewards, strict=True):
            if len(seq.tokens) != len(seq.logprobs) or not seq.tokens:
                raise ValueError("Missing or misaligned rollout logprobs")
            samples.append(Sample(prompt, list(seq.tokens), list(seq.logprobs), reward - mean))
    return samples, {"train/reward": correct / (len(batch) * group_size),
                     "train/degenerate_groups": degenerate, "train/generated_tokens": generated}


def attach_sampler_heads(sampler, samples, k):
    # Keep the real generation distribution (temperature=1, no top-p/top-k filtering).
    # topk_prompt_logprobs[i] scores token i given input[:i].
    for start in range(0, len(samples), 8):
        batch = samples[start:start + 8]
        futures = [
            sampler.sample(prompt=trio.ModelInput.from_ints(s.prompt + s.tokens), num_samples=1,
                           sampling_params=trio.SamplingParams(max_tokens=1),
                           include_prompt_logprobs=True, topk_prompt_logprobs=k)
            for s in batch
        ]
        for s, future in zip(batch, futures, strict=True):
            heads = future.result().topk_prompt_logprobs[len(s.prompt):]
            if len(heads) != len(s.tokens) or any(len(row or []) != k for row in heads):
                raise ValueError("Incomplete sampler top-k at generated token positions")
            s.head_ids = torch.tensor([[v for v, _ in row] for row in heads])
            s.head_logq = torch.tensor([[q for _, q in row] for row in heads])
