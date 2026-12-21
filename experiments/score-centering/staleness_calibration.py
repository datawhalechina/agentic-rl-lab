"""Measure actual-policy mismatch on fixed, independently sampled GSM8K trajectories."""

import json
import random
from pathlib import Path

import numpy as np
import pytrio as trio
import swanlab
from datasets import load_dataset

from data import HERE, MODEL, PROJECT, build_prompt, get_stop_sequences, save_json
from reward import judge, reference_answer
from rollout import rollout
from train import update

OUT = HERE / "outputs" / "staleness-v2"
CAL_SEED = 20261202
CAL_COUNT = 24
GROUP = 8
TOKEN_LIMIT = 384
CAP = 2.


def rows(dataset, ids):
    return [(i, dataset[i]["question"], reference_answer(dataset[i]["answer"])) for i in ids]


def partitions():
    train = load_dataset("openai/gsm8k", "main", split="train")
    # Exclude the original training schedule from both calibration and validation.
    old = set(random.Random(42).sample(range(len(train)), 80))
    pool = sorted(set(range(len(train))) - old)
    random.Random(CAL_SEED).shuffle(pool)
    return train, pool[:CAL_COUNT], pool[CAL_COUNT:CAL_COUNT + 32], pool[CAL_COUNT + 32:]


def probe_samples(sampler, tok, items):
    probes = []
    for idx, question, gold in items:
        prompt = build_prompt(tok, question)
        sequences = sampler.sample(prompt=trio.ModelInput.from_ints(prompt), num_samples=GROUP,
                                   return_text=True, sampling_params=trio.SamplingParams(
                                       temperature=1, top_p=1, seed=idx + CAL_SEED,
                                       max_tokens=TOKEN_LIMIT, stop=get_stop_sequences(tok))).result().sequences
        if len(sequences) != GROUP:
            raise ValueError("Incomplete calibration group")
        correct = sum(judge(s.text if s.text is not None else tok.decode(s.tokens), gold)[1]
                      for s in sequences)
        for seq in sequences:
            if not seq.tokens or len(seq.tokens) != len(seq.logprobs):
                raise ValueError("Missing sampled-token logprobs")
            probes.append(dict(id=idx, prompt=prompt, tokens=list(seq.tokens), logq=list(seq.logprobs),
                               mixed=0 < correct < GROUP))
    return probes


def score_probes(client, probes, *, trainer):
    by_question = {}
    for start in range(0, len(probes), 16):
        batch = probes[start:start + 16]
        if trainer:
            datums = [trio.Datum(model_input=trio.ModelInput.from_ints(p["prompt"] + p["tokens"][:-1]),
                                 loss_fn_inputs={"target_tokens": [0] * (len(p["prompt"]) - 1) + p["tokens"]})
                      for p in batch]
            scored = client.forward(datums, loss_fn="cross_entropy").result().loss_fn_outputs
            current = [item["logprobs"].data[len(p["prompt"])-1:] for item, p in zip(scored, batch, strict=True)]
        else:
            futures = [client.compute_logprobs(trio.ModelInput.from_ints(p["prompt"] + p["tokens"])) for p in batch]
            current = [future.result()[len(p["prompt"]):] for future, p in zip(futures, batch, strict=True)]
        for p, logp in zip(batch, current, strict=True):
            if len(logp) != len(p["tokens"]):
                raise ValueError("Misaligned probe")
            delta = np.asarray(logp, dtype=float) - p["logq"]
            if not np.isfinite(delta).all():
                raise ValueError("Nonfinite probe logprobs")
            by_question.setdefault(p["id"], []).append(delta)
    per_question = []
    for idx, arrays in by_question.items():
        delta = np.concatenate(arrays)
        per_question.append(dict(id=idx, kl=float(-delta.mean()), clip=float((delta > np.log(CAP)).mean()),
                                 tokens=len(delta)))
    flat = np.concatenate([a for arrays in by_question.values() for a in arrays])
    return dict(kl=np.mean([r["kl"] for r in per_question]).item(),
                clip=np.mean([r["clip"] for r in per_question]).item(),
                ratio_p99=float(np.exp(np.quantile(flat, .99))), per_question=per_question)


def paired_lower(current, reference, field):
    a, b = current["per_question"], reference["per_question"]
    if [r["id"] for r in a] != [r["id"] for r in b]:
        raise ValueError("Different calibration questions")
    differences = np.asarray([x[field] - y[field] for x, y in zip(a, b, strict=True)])
    rng = np.random.default_rng(CAL_SEED)
    return float(np.quantile(rng.choice(differences, (4000, len(a))).mean(1), .025))


def choose_interval(probes, measured):
    fraction = np.mean([p["mixed"] for p in probes]).item()
    checks = {}
    for interval in (8, 16):
        # Immediately before the next refresh, lag is interval - 1.
        peak = measured[str(interval - 1)]
        kl = paired_lower(peak, measured["0"], "kl")
        clip = paired_lower(peak, measured["0"], "clip")
        checks[str(interval)] = dict(kl_gain_lower=kl, clip_gain_lower=clip,
                                     eligible=kl > 0 and clip > 0 and fraction > 0)
    # Test the stronger measurable contrast within the proposed budget.
    eligible = [int(i) for i, result in checks.items() if result["eligible"]]
    return dict(mixed_group_fraction=fraction, checks=checks,
                interval=max(eligible) if eligible else None)


def main():
    path = OUT / "calibration.json"
    if path.exists():
        raise FileExistsError(path)
    train, ids, _, pool = partitions()
    run = swanlab.init(project=PROJECT, experiment_name="staleness-v2-calibration",
                       mode="cloud", config=dict(seed=CAL_SEED, probe_questions=CAL_COUNT,
                       group=GROUP, cap=CAP, checked_updates=[0, 7, 8, 15, 16]),
                       logdir=str(HERE / "swanlog"))
    service = trio.ServiceClient(
        display_name=f"{PROJECT}-calibration",
        description="Score Centering staleness calibration session measuring policy mismatch on GSM8K probes.",
    )
    trainer = service.create_lora_training_client(
        base_model=MODEL,
        rank=32,
        seed=CAL_SEED,
        display_name=f"{PROJECT}-calibration-train",
        description="LoRA training run for calibrating effective-update policy staleness on GSM8K.",
    )
    tok = trainer.get_tokenizer()
    sampler = trainer.save_weights_and_get_sampling_client()
    probes = probe_samples(sampler, tok, rows(train, ids))
    save_json(OUT / "probe-trajectories.json", probes)
    measured = {}
    result = dict(url=run.url, probe_ids=ids, trainer=measured, sampler_checkpoint_proxies={})
    for record in sorted((HERE / "outputs").glob("gsm8k-*-s42.json")):
        previous = json.loads(record.read_text(encoding="utf-8"))
        if not previous.get("checkpoint"):
            continue
        client = service.create_sampling_client(base_model=MODEL, model_path=previous["checkpoint"])
        name = previous["config"]["method"]
        result["sampler_checkpoint_proxies"][name] = score_probes(client, probes, trainer=False)
        print("scored historical checkpoint", name, flush=True)
    adam = trio.AdamParams(learning_rate=4e-5, beta1=.9, beta2=.95)
    updates = cursor = 0
    while True:
        if updates in (0, 7, 8, 15, 16) and str(updates) not in measured:
            measured[str(updates)] = score_probes(trainer, probes, trainer=True)
            metrics = {k: v for k, v in measured[str(updates)].items() if k != "per_question"}
            swanlab.log({f"probe/{k}": v for k, v in metrics.items()}, step=updates)
            save_json(OUT / "calibration-progress.json", result)
            print("trainer probe", updates, metrics, flush=True)
        if updates == 16:
            break
        batch = rows(train, pool[cursor:cursor + 4])
        cursor += 4
        samples, metrics = rollout(sampler, tok, batch, GROUP, TOKEN_LIMIT, CAL_SEED)
        if samples:
            update(trainer, samples, "tis", CAP, metrics["train/generated_tokens"])
            trainer.optim_step(adam).result()
            updates += 1
            print("calibration update", updates, flush=True)
    result["decision"] = choose_interval(probes, measured)
    result["pilot_training_ids"] = pool[:cursor]
    save_json(path, result)
    swanlab.log({"probe/selected_interval": result["decision"]["interval"] or 0,
                 "probe/mixed_group_fraction": result["decision"]["mixed_group_fraction"]}, step=17)
    print(result["decision"], flush=True)
    run.finish()


if __name__ == "__main__":
    main()
