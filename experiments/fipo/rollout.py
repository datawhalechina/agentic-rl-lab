"""Group sampling, binary rewards and unnormalized group-centered advantages."""

from dataclasses import dataclass
from inspect import Parameter, signature

from data import build_prompt, get_stop_sequences
from reward import judge


def named_client(factory, *, display_name, description, **kwargs):
    """Pass run metadata on supporting SDKs. PyTRIO 0.2.11 lacks these keywords."""
    params = signature(factory).parameters
    accepts_kwargs = any(p.kind == Parameter.VAR_KEYWORD for p in params.values())
    if accepts_kwargs or "display_name" in params:
        kwargs["display_name"] = display_name
    if accepts_kwargs or "description" in params:
        kwargs["description"] = description
    return factory(**kwargs)


@dataclass
class Sample:
    prompt: list[int]
    tokens: list[int]
    logq: list[float]
    reward: int
    advantage: float


def compute_group_advantages(rewards):
    if not rewards or min(rewards) == max(rewards):
        return None
    mean = sum(rewards) / len(rewards)
    return [reward - mean for reward in rewards]


def rollout(sampler, tokenizer, batch, group_size, max_tokens, seed):
    import pytrio as trio

    pending = []
    for row in batch:
        prompt = build_prompt(tokenizer, row.question)
        future = sampler.sample(
            prompt=trio.ModelInput.from_ints(prompt),
            num_samples=group_size,
            return_text=True,
            sampling_params=trio.SamplingParams(
                max_tokens=max_tokens,
                temperature=1,
                top_p=1,
                stop=get_stop_sequences(tokenizer),
                seed=seed + row.idx,
            ),
        )
        pending.append((prompt, row.answer, future))

    samples = []
    correct = generated = degenerate = 0
    for prompt, gold, future in pending:
        seqs = future.result().sequences
        if len(seqs) != group_size:
            raise ValueError("Incomplete rollout group")
        rewards = [
            judge(s.text if s.text is not None else tokenizer.decode(s.tokens), gold)[1]
            for s in seqs
        ]
        correct += sum(rewards)
        generated += sum(len(s.tokens) for s in seqs)
        advantages = compute_group_advantages(rewards)
        if advantages is None:
            degenerate += 1
            continue
        for seq, reward, advantage in zip(seqs, rewards, advantages, strict=True):
            if (
                not seq.tokens
                or seq.logprobs is None
                or len(seq.tokens) != len(seq.logprobs)
            ):
                raise ValueError("Missing or misaligned rollout logprobs")
            samples.append(
                Sample(prompt, list(seq.tokens), list(seq.logprobs), reward, advantage)
            )
    return samples, {
        "train/reward": correct / (len(batch) * group_size),
        "train/degenerate_groups": degenerate,
        "train/generated_tokens": generated,
    }
