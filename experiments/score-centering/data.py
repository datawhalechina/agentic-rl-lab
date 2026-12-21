"""GSM8K splits and the Qwen prompt used in the recorded experiments."""

import json
import random
from pathlib import Path

from datasets import load_dataset

from reward import reference_answer

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3.5-4B"
PROJECT = "agentic-rl-lab-score-centering"
PROMPT_TEMPLATE = json.loads((HERE / "prompt-template.json").read_text(encoding="utf-8"))


def build_prompt(tokenizer, question):
    text = PROMPT_TEMPLATE["before_question"] + question + PROMPT_TEMPLATE["after_question"]
    return tokenizer.encode(text, add_special_tokens=False)


def get_stop_sequences(tokenizer):
    stops = ["<|im_end|>"]
    if tokenizer.eos_token and tokenizer.eos_token not in stops:
        stops.insert(0, tokenizer.eos_token)
    return stops


def examples(split, count, seed):
    data = load_dataset("openai/gsm8k", "main", split=split)
    ids = random.Random(seed).sample(range(len(data)), count)
    return [
        (idx, data[idx]["question"], reference_answer(data[idx]["answer"]))
        for idx in ids
    ]


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
