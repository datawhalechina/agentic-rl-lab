"""Compare token-level off-policy corrections with controlled sampler staleness."""

import argparse
from time import monotonic

import pytrio as trio
import swanlab
import torch

from data import HERE, MODEL, PROJECT, examples, save_json
from eval import evaluate_checkpoint
from loss import CENTERED, METHODS, token_objective
from rollout import attach_sampler_heads, rollout


def update_ppo(trainer, samples, denominator):
    """Use the GRPO chapter's built-in PPO loss on the same token budget as the custom losses."""
    datums = []
    for sample in samples:
        padding = len(sample.prompt) - 1
        advantage = sample.advantage / denominator
        datums.append(trio.Datum(
            model_input=trio.ModelInput.from_ints(sample.prompt + sample.tokens[:-1]),
            loss_fn_inputs={
                "target_tokens": [0] * padding + sample.tokens,
                "logprobs": [0.] * padding + sample.logq,
                "advantages": [0.] * padding + [advantage] * len(sample.tokens),
            },
        ))
    result = trainer.forward_backward(datums, loss_fn="ppo").result()
    ratios = torch.cat([
        (torch.tensor(out["logprobs"].data[-len(s.tokens):]) - torch.tensor(s.logq)).exp()
        for s, out in zip(samples, result.loss_fn_outputs, strict=True)
    ])
    return {"train/ratio_p99": ratios.quantile(.99).item(), "train/ratio_max": ratios.max().item(),
            "train/trainer_input_tokens_per_pass": sum(len(d.model_input.to_ints()) for d in datums)}


def update(trainer, samples, method, cap, denominator):
    if method == "ppo":
        return update_ppo(trainer, samples, denominator)
    datums = []
    for sample in samples:
        model_input = trio.ModelInput.from_ints(sample.prompt + sample.tokens[:-1])
        prefix_targets = [0] * (len(sample.prompt) - 1)
        # Each column queries a different target at every position on the SAME input.
        columns = [sample.tokens]
        if sample.head_ids is not None:
            columns.extend(sample.head_ids.T.tolist())
        for column in columns:
            datums.append(trio.Datum(model_input=model_input,
                                     loss_fn_inputs={"target_tokens": prefix_targets + column}))

    def loss_fn(_, logprobs):
        losses, ratios, coverage = [], [], []
        cursor = 0
        for sample in samples:
            offset = len(sample.prompt) - 1
            logp = logprobs[cursor][offset:]
            logq = torch.tensor(sample.logq)
            cursor += 1
            head_logp = None
            if sample.head_ids is not None:
                k = sample.head_ids.size(1)
                head_logp = torch.stack([lp[offset:] for lp in logprobs[cursor:cursor+k]], dim=-1)
                coverage.append(sample.head_logq.exp().sum(-1))
                cursor += k
            objective = token_objective(method, logp, logq, cap, head_logp, sample.head_logq)
            losses.append(-sample.advantage * objective.sum())
            ratios.append((logp.detach() - logq).exp())
        if cursor != len(logprobs):
            raise ValueError("Unexpected number of trainer target columns")
        loss = torch.stack(losses).sum() / denominator
        ratios = torch.cat(ratios)
        if not torch.isfinite(loss) or not torch.isfinite(ratios).all():
            raise FloatingPointError("Non-finite correction")
        metrics = {"train/surrogate": loss.item(), "train/ratio_p99": ratios.quantile(.99).item(),
                   "train/ratio_max": ratios.max().item(),
                   "train/ratio_above_cap": (ratios > cap).float().mean().item()}
        if coverage:
            metrics["train/sampler_head_mass"] = torch.cat(coverage).mean().item()
        return loss, metrics

    result = trainer.forward_backward_custom(datums, loss_fn).result()
    metrics = {key: value for key, value in result.metrics.items() if key.startswith("train/")}
    metrics["train/trainer_input_tokens_per_pass"] = sum(len(d.model_input.to_ints()) for d in datums)
    return metrics


def train(args):
    name = args.name or f"gsm8k-{args.method}-s{args.seed}"
    path = HERE / "outputs" / f"{name}.json"
    if path.exists():
        raise FileExistsError(f"Existing experiment at {path}. Choose a new --name.")
    config = {**vars(args), "model": MODEL, "temperature": 1, "top_p": 1, "lora_rank": 32,
              "eval_temperature": 0, "eval_seed": 42, "eval_split": "test"}
    train_rows = examples("train", args.steps * args.batch_size, args.seed)
    service = trio.ServiceClient(
        display_name=PROJECT,
        description="Score Centering training session comparing off-policy corrections under controlled sampler staleness.",
    )
    trainer = service.create_lora_training_client(
        base_model=MODEL,
        rank=32,
        seed=args.seed,
        display_name=f"{PROJECT}-{name}",
        description="LoRA GRPO training on GSM8K comparing token-level off-policy corrections.",
    )
    try:
        run = swanlab.init(project=PROJECT, experiment_name=name, mode="cloud",
                           config=config, logdir=str(HERE / "swanlog"))
        tokenizer = trainer.get_tokenizer()
        adam = trio.AdamParams(learning_rate=args.learning_rate, beta1=.9, beta2=.95)
        history = []
        updates = 0
        started = monotonic()
        for step in range(args.steps):
            if step % args.sync_every == 0:
                sampler = trainer.save_weights_and_get_sampling_client()
                snapshot = updates
            batch = train_rows[step * args.batch_size:(step + 1) * args.batch_size]
            samples, metrics = rollout(sampler, tokenizer, batch, args.group_size, args.max_tokens,
                                       args.seed)
            metrics["train/sampler_lag"] = updates - snapshot
            if samples:
                if args.method in CENTERED:
                    attach_sampler_heads(sampler, samples, args.top_k)
                metrics.update(update(trainer, samples, args.method, args.cap,
                                      metrics["train/generated_tokens"]))
                trainer.optim_step(adam).result()
                updates += 1
            metrics["train/updates"] = updates
            metrics["train/seconds"] = monotonic() - started
            history.append({"step": step + 1, "question_ids": [idx for idx, _, _ in batch], **metrics})
            swanlab.log(metrics, step=step + 1)
            print(f"{name} step {step+1}/{args.steps}: {metrics}", flush=True)
        weights = trainer.save_weights_for_sampler(name=f"score-{args.method}-{run.id}").result().path
        result = dict(config=config, checkpoint=weights, url=run.url, history=history)
        save_json(path, result)
    finally:
        del trainer
    evaluate_checkpoint(path, run, tokenizer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=(*METHODS, "ppo"), required=True)
    parser.add_argument("--name")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--sync-every", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--cap", type=float, default=2.)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-count", type=int, default=64)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.sync_every, args.top_k, args.max_tokens,
           args.cap, args.learning_rate, args.eval_count) <= 0 or args.group_size < 2:
        parser.error("Positive values and a group size of at least two are required.")
    train(args)
