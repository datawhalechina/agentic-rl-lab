"""用同一套工具与预算评测 Base、SFT 或后续 RL 的本地权重。

从仓库根目录运行：

uv run --project local python experiments/spec-o3/local/eval_torch.py \
    --output outputs/spec-o3-base-dev \
    --max-tokens 6144 \
    --max-seq-len 16384

uv run --project local python experiments/spec-o3/local/eval_torch.py \
    --model-path '<本地 adapter 目录>' \
    --output outputs/spec-o3-sft-dev \
    --max-tokens 6144 \
    --max-seq-len 16384

uv run --project local python experiments/spec-o3/local/eval_torch.py \
    --base-model Qwen/Qwen3.8-27B \
    --model-path '<本地 adapter 目录>' \
    --output outputs/spec-o3-rl-27b-sft \
    --max-tokens 6144 \
    --max-seq-len 16384

默认使用 experiments/spec-o3/datasets/rl/bench_dev.jsonl；输出分类指标、完整轨迹和工具图片。
--base-model 必须与 adapter 权重的基模一致。
未指定 --model-revision 时，沿用 adapter 中保存的版本；单独评测 4B 使用固定版本。
不传 --model-path 时，仅为 Base 追加最终答案格式提醒；SFT/RL 使用原始提示词。
分类答案取最后一个 </think> 后的最后一个完整 answer 块；格式合规率单独统计。
"""

import argparse
import asyncio
import json
from pathlib import Path
import re
import sys

from dotenv import load_dotenv
from tqdm import tqdm
from transformers import AutoImageProcessor

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from local.tool_training import add_local_args, evaluation_sampler, jsonable
from local.upstream import load_module

protocol = load_module("spec-o3", "protocol.py")
rollout = load_module("spec-o3", "rollout.py").rollout
BASE_MODEL = protocol.BASE_MODEL
MODEL_REVISION = protocol.MODEL_REVISION


def extract_answer(text):
    """只读思考结束后的正文，取最后一个完整答案块中的 YES/NO。"""
    _, thinking_end, body = text.rpartition("</think>")
    if not thinking_end:
        return None
    answers = re.findall("<answer>\\s*\\\\boxed\\{(YES|NO)\\}.*?</answer>", body, re.S)
    return answers[-1] if answers else None


def classification_metrics(results):
    """返回各任务的 TP/FP/FN、P/R/F1、准确率与格式率，以及整体宏平均和工具调用统计。"""
    metrics = {}
    for task in sorted({row["task"] for row in results}):
        rows = [row for row in results if row["task"] == task]
        tp = sum((row["label"] == "YES" and row["prediction"] == "YES" for row in rows))
        fp = sum((row["label"] == "NO" and row["prediction"] == "YES" for row in rows))
        fn = sum((row["label"] == "YES" and row["prediction"] != "YES" for row in rows))
        metrics[task] = {
            "count": len(rows),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "accuracy": sum((row["label"] == row["prediction"] for row in rows))
            / len(rows),
            "format_rate": sum((row["format_ok"] for row in rows)) / len(rows),
        }
    observations = [
        turn["observation"]
        for row in results
        for turn in row["turns"]
        if "observation" in turn
    ]
    return {
        "tasks": metrics,
        "macro_f1": sum((item["f1"] for item in metrics.values())) / len(metrics),
        "accuracy": sum((row["label"] == row["prediction"] for row in results))
        / len(results),
        "format_rate": sum((row["format_ok"] for row in results)) / len(results),
        "mean_turns": sum((len(row["turns"]) for row in results)) / len(results),
        "tool_calls": len(observations),
        "tool_successes": sum((obs["ok"] for obs in observations)),
    }


async def main(args):
    """加载评测数据和模型，异步生成轨迹并写出评测结果。"""
    load_dotenv()
    if args.model_path is None and args.model_revision is None:
        args.model_revision = (
            MODEL_REVISION if args.base_model == BASE_MODEL else "main"
        )
    rows = [json.loads(line) for line in args.data.read_text().splitlines()]
    if args.model_path is None:
        for row in rows:
            row["messages"][-1]["content"].append(
                {
                    "type": "text",
                    "text": "\n\nFor your final answer, after thinking, output only <answer>\\boxed{YES}your justification</answer> or <answer>\\boxed{NO}your justification</answer>, with all justification inside the answer tags and no text outside them.",
                }
            )
    # 先读取 adapter 中的基座与 revision，再用同一版本处理评测图片。
    sampler, tokenizer = evaluation_sampler(args)
    processor = AutoImageProcessor.from_pretrained(
        args.base_model, revision=args.model_revision, backend="pil"
    )
    sampler.processor = processor
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    with (
        (args.output / "trajectories.jsonl").open("w", encoding="utf-8") as file,
        tqdm(total=len(rows), desc="Evaluating", unit="sample") as progress,
    ):
        for start in range(0, len(rows), args.concurrency):
            batch = rows[start : start + args.concurrency]
            trajectories = await asyncio.gather(
                *(
                    rollout(
                        row,
                        sampler,
                        tokenizer,
                        processor,
                        args.output / "images" / row["id"],
                        max_turns=args.max_turns,
                        max_tokens=args.max_tokens,
                        max_seq_len=args.max_seq_len,
                        temperature=args.temperature,
                        seed=args.seed + start + index,
                    )
                    for index, row in enumerate(batch)
                )
            )
            for result in trajectories:
                record = {
                    key: value for key, value in result.items() if key != "model_input"
                }
                final_text = record["turns"][-1]["text"] if record["turns"] else ""
                record["prediction"] = extract_answer(final_text)
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
                results.append(
                    {
                        key: record[key]
                        for key in ("task", "label", "prediction", "format_ok", "turns")
                    }
                )
            file.flush()
            progress.update(len(trajectories))
    metrics = classification_metrics(results)
    config = {
        **vars(args),
        "data": str(args.data),
        "output": str(args.output),
        "base_format_reminder": args.model_path is None,
        "answer_extraction": "last_answer_after_last_think",
    }
    (args.output / "metrics.json").write_text(
        json.dumps(
            {"config": jsonable(config), **metrics}, ensure_ascii=False, indent=2
        )
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).parent.parent / "datasets/rl/bench_dev.jsonl",
    )
    parser.add_argument(
        "--base-model",
        default=BASE_MODEL,
        help="评测使用的基座模型；提供 adapter 时从其配置读取基座",
    )
    parser.add_argument(
        "--model-revision",
        help="模型 HF 版本；未指定时读取 adapter 保存的版本，单独评测 4B 使用 protocol.py 的 MODEL_REVISION",
    )
    parser.add_argument(
        "--model-path", help="本地 adapter 或完整模型目录；留空评测基座"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-seq-len", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42)
    add_local_args(parser, "spec-o3", evaluation=True)
    asyncio.run(main(parser.parse_args()))
