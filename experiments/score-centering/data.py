"""GSM8K splits and the shared boxed-answer protocol."""

import json
import random
import sys
from pathlib import Path

from datasets import load_dataset

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3.5-4B"
PROJECT = "agentic-rl-lab-score-centering"

sys.path.insert(0, str(HERE.parent / "grpo"))
from gsm8k import build_prompt, extract_boxed, extract_gsm8k_answer, get_stop_sequences, grade_answer


def examples(split, count, seed):
    data = load_dataset("openai/gsm8k", "main", split=split)
    ids = random.Random(seed).sample(range(len(data)), count)
    return [
        (idx, data[idx]["question"], extract_gsm8k_answer(data[idx]["answer"]))
        for idx in ids
    ]


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
