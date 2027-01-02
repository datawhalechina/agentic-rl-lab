"""Deterministic GSM8K subsets, local exercises and experiment records."""

import json
import random
from dataclasses import dataclass
from pathlib import Path

from reward import reference_answer

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3.5-4B"
PROJECT = "agentic-rl-lab-fipo"
PROMPT_TEMPLATE = json.loads(
    (HERE / "prompt-template.json").read_text(encoding="utf-8")
)


@dataclass(frozen=True)
class MathExample:
    idx: int
    question: str
    answer: str


def build_prompt(tokenizer, question):
    text = (
        PROMPT_TEMPLATE["before_question"]
        + question
        + PROMPT_TEMPLATE["after_question"]
    )
    return tokenizer.encode(text, add_special_tokens=False)


def get_stop_sequences(tokenizer):
    stops = ["<|im_end|>"]
    if tokenizer.eos_token and tokenizer.eos_token not in stops:
        stops.insert(0, tokenizer.eos_token)
    return stops


def offline_examples(count, seed):
    if type(count) is not int or count < 0:
        raise ValueError("count must be a nonnegative integer")
    rng = random.Random(seed)
    rows = []
    for i in range(count):
        a, b = rng.randint(3, 40), rng.randint(2, 15)
        if i % 2:
            sold = rng.randint(1, a * b - 1)
            question = (
                f"Mira packs {a} boxes with {b} pears each. She sells {sold} pears. "
                "How many pears are left?"
            )
            answer = a * b - sold
        else:
            question, answer = f"What is {a} + {b}?", a + b
        rows.append(MathExample(i, question, str(answer)))
    return rows


def examples(split, count, seed, *, offline=False):
    if offline:
        return offline_examples(count, seed)
    from datasets import load_dataset

    data = load_dataset("openai/gsm8k", "main", split=split)
    ids = random.Random(seed).sample(range(len(data)), count)
    return [
        MathExample(i, data[i]["question"], reference_answer(data[i]["answer"]))
        for i in ids
    ]


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    tmp.replace(path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]
