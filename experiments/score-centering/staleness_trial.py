"""Run a calibrated staleness experiment on the effective-update clock."""

import argparse
import json
import random
from time import monotonic

import pytrio as trio
import swanlab
from datasets import load_dataset

from data import HERE, MODEL, PROJECT, save_json
from eval import evaluate_rows
from loss import CENTERED, METHODS
from rollout import attach_sampler_heads, rollout
from staleness_calibration import CAP, GROUP, OUT, TOKEN_LIMIT, partitions, rows
from train import update

UPDATES = 64
EVAL_EVERY = 4
TRAINING_SEED = 31415


def final_sets(test):
    original = random.Random(42).sample(range(len(test)), 64)
    remaining = sorted(set(range(len(test))) - set(original))
    fresh = random.Random(90127).sample(remaining, 128)
    return {"original": original, "fresh": fresh}


def run_trial(method, seed, condition):
    calibration = json.loads((OUT / "calibration.json").read_text(encoding="utf-8"))
    pressure = calibration["decision"]["interval"]
    if pressure is None:
        raise ValueError("The calibration did not separate the proposed lag levels")
    interval = 1 if condition == "sync" else pressure
    name = f"staleness-v2-{method}-i{interval}-s{seed}"
    path = OUT / f"{name}.json"
    train, _, val, pool = partitions()
    pilot = set(calibration["pilot_training_ids"])
    order = [idx for idx in pool if idx not in pilot]
    random.Random(seed).shuffle(order)
    config = dict(method=method, seed=seed, interval=interval, model=MODEL, max_tokens=TOKEN_LIMIT,
                  group_size=GROUP, batch_size=4, updates=UPDATES, eval_every=EVAL_EVERY,
                  learning_rate=4e-5, rank=32, top_k=8, cap=CAP, validation_ids=val,
                  calibration_url=calibration["url"])
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if state and state.get("finished"):
        print(name, "already complete", flush=True)
        return
    if state and state["config"] != config:
        raise ValueError("Saved trial configuration differs")
    service = trio.ServiceClient(
        display_name=f"{PROJECT}-staleness-trial",
        description="Score Centering calibrated staleness trial session on the effective-update clock.",
    )
    tracking = dict(project=PROJECT, mode="cloud", logdir=str(HERE / "swanlog"))
    if state:
        run = swanlab.init(**tracking, id=state["run_id"], resume="must")
    else:
        run = swanlab.init(**tracking, experiment_name=name, config=config)
        state = dict(config=config, run_id=run.id, url=run.url, updates=0, cursor=0,
                     history=[], validation=[], seconds=0, optimizer_state=None)
        save_json(path, state)
    started = monotonic()
    elapsed = state["seconds"]
    test = load_dataset("openai/gsm8k", "main", split="test")
    if not state.get("checkpoint"):
        if state["optimizer_state"]:
            trainer = service.create_training_client_from_state_with_optimizer(
                state["optimizer_state"],
                display_name=f"{PROJECT}-{name}",
                description="Resumed LoRA training run for calibrated staleness trial on GSM8K.",
            )
        else:
            trainer = service.create_lora_training_client(
                base_model=MODEL,
                rank=32,
                seed=seed,
                display_name=f"{PROJECT}-{name}",
                description="LoRA training run for calibrated staleness trial on GSM8K.",
            )
        tokenizer = trainer.get_tokenizer()
        adam = trio.AdamParams(learning_rate=config["learning_rate"], beta1=.9, beta2=.95)
        snapshot = None
        while True:
            u = state["updates"]
            current = None
            if u % EVAL_EVERY == 0 and (not state["validation"] or state["validation"][-1]["updates"] != u):
                current = trainer.save_weights_and_get_sampling_client()
                metrics, answers = evaluate_rows(current, tokenizer, rows(train, val), 4811, TOKEN_LIMIT)
                state["validation"].append(dict(updates=u, accuracy=metrics["eval/accuracy"], answers=answers))
                swanlab.log({"validation/accuracy": metrics["eval/accuracy"], "train/effective_updates": u},
                            step=state["cursor"] // 4)
                print(name, "validation", u, metrics["eval/accuracy"], flush=True)
            if u == UPDATES:
                state["checkpoint"] = trainer.save_weights_for_sampler(name=f"final-{run.id}").result().path
                state["seconds"] = elapsed + monotonic() - started
                save_json(path, state)
                break
            if u % interval == 0 and snapshot != u:
                sampler = current or trainer.save_weights_and_get_sampling_client()
                snapshot = u
            # Recovery states fall on both sync and validation boundaries.
            if u and u % 16 == 0 and state.get("saved_at") != u:
                ckpt = trainer.save_state(name=f"resume-{u}-{run.id}", ttl_seconds=7*86400).result()
                state.update(optimizer_state=ckpt.path, saved_at=u, seconds=elapsed + monotonic() - started)
                save_json(path, state)
            cursor = state["cursor"]
            ids = order[cursor:cursor + 4]
            if len(ids) != 4:
                raise RuntimeError("Exhausted training split without enough mixed groups")
            samples, metrics = rollout(sampler, tokenizer, rows(train, ids), GROUP, TOKEN_LIMIT, seed)
            state["cursor"] = cursor + 4
            metrics["train/sampler_lag"] = u - snapshot
            if samples:
                if method in CENTERED:
                    attach_sampler_heads(sampler, samples, config["top_k"])
                metrics.update(update(trainer, samples, method, CAP, metrics["train/generated_tokens"]))
                trainer.optim_step(adam).result()
                state["updates"] = u + 1
            metrics["train/effective_updates"] = state["updates"]
            metrics["train/zero_group_fraction"] = metrics["train/degenerate_groups"] / 4
            state["history"].append(dict(question_ids=ids, **metrics))
            swanlab.log(metrics, step=state["cursor"] // 4)
    sampler = service.create_sampling_client(base_model=MODEL, model_path=state["checkpoint"])
    tokenizer = sampler.get_tokenizer()
    for label, ids in final_sets(test).items():
        if label not in state:
            metrics, answers = evaluate_rows(sampler, tokenizer, rows(test, ids), 42, TOKEN_LIMIT)
            state[label] = dict(metrics=metrics, answers=answers)
            save_json(path, state)
        swanlab.log({f"{label}/{k.split('/')[-1]}": v for k, v in state[label]["metrics"].items()},
                    step=state["cursor"] // 4 + (1 if label == "original" else 2))
    run.finish()
    state["finished"] = True
    save_json(path, state)
    print(name, state["fresh"]["metrics"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, default=TRAINING_SEED)
    parser.add_argument("--condition", choices=("sync", "pressure"), required=True)
    args = parser.parse_args()
    run_trial(args.method, args.seed, args.condition)
