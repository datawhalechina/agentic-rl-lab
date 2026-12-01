"""在固定的 100 条 GeoQA test 样本上评测单个模型。

从仓库根目录评测 Base：

uv run --project local python experiments/vision-grpo/local/eval_torch.py

评测训练后模型：

uv run --project local python experiments/vision-grpo/local/eval_torch.py \
    --model-path '<本地 adapter 目录>'
"""

import asyncio
import json
from pathlib import Path
import sys

from transformers import AutoImageProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from local.torch_runtime import parse_chapter_args, load_policy
from local.sampling import make_torch_sampler
from local.upstream import load_module


def parse_args(argv=None):
    args = parse_chapter_args("vision-grpo", entry="eval.py", argv=argv)
    if args.limit < 1:
        raise ValueError("--limit 必须为正整数")
    return args


async def evaluate(args):
    """对指定 GeoQA 样本贪心采样，写入预测和准确率等指标。"""
    official = load_module("vision-grpo", "eval.py")
    data = official.load_eval_data(args.dataset_dir.expanduser().resolve(), args.limit)
    if len(data) == 0:
        raise ValueError("GeoQA 评测集为空；请确认 test.parquet 含有样本")
    model, tokenizer = load_policy(args, evaluation=True)
    image_processor = AutoImageProcessor.from_pretrained(
        args.base_model, revision=args.revision, backend="pil"
    )
    sampler = make_torch_sampler(model, tokenizer, args, processor=image_processor)
    params = official.trio.SamplingParams(
        max_tokens=args.max_tokens,
        seed=official.EVAL_SEED,
        temperature=0.0,
        stop="<|im_end|>",
    )
    results = []
    for row in data:
        prompt = official.trio.ModelInput(
            chunks=official.build_prompt_chunks(
                tokenizer,
                image_processor,
                row["image"],
                str(row["subject"]),
                [str(choice) for choice in row["choices"]],
            )
        )
        response = await sampler.sample_async(
            prompt=prompt, num_samples=1, sampling_params=params, return_text=True, score_completion=False
        )
        text, prediction = official.parse_response(response, tokenizer)
        results.append(
            {
                "id": int(row["id"]),
                "gold": official.CHOICE_LETTERS[int(row["label"])],
                "prediction": prediction,
                "text": text,
            }
        )
    metrics = {
        "accuracy": sum(row["prediction"] == row["gold"] for row in results)
        / len(results),
        "format_rate": sum(row["prediction"] is not None for row in results)
        / len(results),
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "base_model": args.base_model,
                "model_path": args.model_path,
                "eval_seed": official.EVAL_SEED,
                "eval_size": len(results),
                "metrics": metrics,
                "samples": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(evaluate(parse_args()))
