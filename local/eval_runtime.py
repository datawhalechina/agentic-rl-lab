# 共享模型加载，AIME 的逐题评测与汇总直接调用章节脚本函数。

import asyncio
import json
from pathlib import Path

from peft import PeftConfig

from local.sampling import make_evaluation_sampler
from local.torch_runtime import adapter_revision, load_adapter, load_base_model
from local.upstream import load_module, parse_original_args


def run_aime(chapter, *, script="eval.py", argv=None):
    """复用章节脚本评测本地模型，将 AIME 逐题结果和汇总写入 JSONL。"""
    original = load_module(chapter, script)

    def local_arguments(parser):
        """为章节评测参数解析器添加本地模型与设备选项。"""
        parser.description = "在 AIME25 上评测本地基座模型或 PEFT adapter。"
        parser._option_string_actions["--model-path"].help = (
            "本地 PEFT adapter 目录；留空评测基座模型"
        )
        parser.add_argument(
            "--adapter",
            dest="model_path",
            help="本地 PEFT adapter 目录；与 --model-path 同义",
        )
        parser.add_argument("--device", default="cuda:0")
        parser.add_argument(
            "--dtype", choices=("bfloat16", "float32"), default="bfloat16"
        )
        parser.add_argument("--revision", default=None)
        parser.add_argument("--logprob-chunk-size", type=int, default=64)

    args = parse_original_args(original, local_arguments, argv)
    if args.model_path:
        path = Path(args.model_path)
        if not (path / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"--model-path 需要包含 adapter_config.json 的本地目录：{path}"
            )
        config = PeftConfig.from_pretrained(str(path))
        args.base_model = config.base_model_name_or_path or args.base_model
    args.revision = adapter_revision(args.model_path, args.revision)
    model, tokenizer = load_base_model(
        args.base_model, args.revision, args.device, args.dtype
    )
    if args.model_path:
        model = load_adapter(model, str(path), is_trainable=False)
    sampler = make_evaluation_sampler(model, tokenizer, args, chapter=chapter)
    dataset = original.load_aime25(args.dataset_path, args.limit)

    async def evaluate():
        """按配置限制并发评测数据集，按输入顺序返回结果。"""
        semaphore = asyncio.Semaphore(args.concurrency)
        return list(
            await asyncio.gather(
                *[
                    original.evaluate_problem(
                        index, dict(row), sampler, tokenizer, args, semaphore
                    )
                    for index, row in enumerate(dataset)
                ]
            )
        )

    results = asyncio.run(evaluate())
    summary = original.summarize(results, args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in [*results, summary]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"评测结果：{args.output}")
