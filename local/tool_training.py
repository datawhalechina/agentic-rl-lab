# 工具章节共用的模型加载、Datum 前向和文件记录。
#
# 数据分组、工具循环、奖励、损失分母和 optimizer.step 都留在章节入口。

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from peft import PeftConfig

from local.multimodal import model_input_to_hf
from local.sampling import add_generation_batch_args, make_torch_sampler
from local.torch_runtime import (
    adapter_revision,
    aligned_token_logprobs,
    attach_lora,
    load_adapter,
    load_base_model,
)

DEFAULT_TARGETS = (
    "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,"
    "in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj"
)


def add_local_args(parser, chapter, *, evaluation=False, generation=True):
    """仅增加本地执行参数，保留章节原有实验参数及其默认值。"""
    options = parser._option_string_actions
    additions = [
        ("--device", dict(default="cuda:0")),
        ("--dtype", dict(choices=("bfloat16", "float32"), default="bfloat16")),
        ("--revision", dict(default=None)),
        ("--logprob-chunk-size", dict(type=int, default=64)),
    ]
    if not evaluation:
        additions += [
            ("--target-modules", dict(default=DEFAULT_TARGETS)),
            ("--lora-alpha", dict(type=int, default=None)),
            (
                "--gradient-checkpointing",
                dict(action=argparse.BooleanOptionalAction, default=True),
            ),
            (
                "--output-dir",
                dict(type=Path, default=Path("outputs") / f"{chapter}-torch"),
            ),
            ("--swanlab-workspace", dict(default=None)),
            ("--swanlab-logdir", dict(type=Path, default=None)),
        ]
    for name, kwargs in additions:
        if name not in options:
            if name == "--revision" and "--model-revision" in options:
                parser.add_argument(
                    name,
                    dest="model_revision",
                    action=type(options["--model-revision"]),
                    default=argparse.SUPPRESS,
                    help="--model-revision 的别名",
                )
            else:
                parser.add_argument(name, **kwargs)
    if generation:
        add_generation_batch_args(parser)
    parser.set_defaults(chapter=chapter)


def jsonable(value):
    """递归将路径转为字符串、元组转为列表，便于 JSON 序列化。"""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(item) for item in value]
    return value


def load_policy(args, *, adapter=None, training=True):
    """按 args.dtype 加载策略和 tokenizer。

    adapter 可指向完整模型或 PEFT 适配器。训练时如未加载适配器，则新建 LoRA。
    """
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    revision = getattr(args, "model_revision", None) or getattr(args, "revision", None)
    merged = (
        adapter
        and (Path(adapter) / "config.json").is_file()
        and not (Path(adapter) / "adapter_config.json").is_file()
    )
    if adapter and not merged:
        adapter_config = PeftConfig.from_pretrained(str(adapter))
        args.base_model = adapter_config.base_model_name_or_path
        revision = adapter_revision(
            adapter,
            revision if getattr(args, "model_revision_explicit", True) else None,
        )
    model_path = str(adapter) if merged else args.base_model
    if merged:
        # 评测图像处理器和运行记录也使用这个完整模型目录。
        args.base_model = model_path
    model, tokenizer = load_base_model(model_path, revision, args.device, args.dtype)
    # 后续图像处理器与模型权重使用同一 commit，不再重新解析可变分支。
    resolved_revision = getattr(model.config, "_commit_hash", None) or revision
    if hasattr(args, "model_revision"):
        args.model_revision = resolved_revision
    else:
        args.revision = resolved_revision
    if merged:
        adapter = None
    if adapter:
        model = load_adapter(model, str(adapter), is_trainable=training)
    elif training:
        rank = getattr(args, "lora_rank", getattr(args, "rank", 32))
        model, _ = attach_lora(
            model, rank, args.lora_alpha or rank, args.target_modules, strict=False
        )
    if training and args.gradient_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    elif training:
        model.gradient_checkpointing_disable()
    if training:
        # 保留训练态以启用 activation checkpoint；把 dropout 本身设为零。
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
    else:
        model.eval()
    return model, tokenizer


def evaluation_sampler(args, *, processor=None):
    """返回本地评测采样器和 tokenizer。Search-R1 和 ReTool 由调用方解码回答。"""
    model, tokenizer = load_policy(
        args, adapter=getattr(args, "model_path", None), training=False
    )
    sampler = make_torch_sampler(model, tokenizer, args, processor=processor)
    if args.chapter in {"search-r1", "retool"}:
        sampler = ToolTextFallback(sampler)
    return sampler, tokenizer


class ToolTextFallback:
    """让工具/环境 rollout 用 token 解码回退分支，避免 EOS 干扰尾部校验。"""

    def __init__(self, sampler):
        """保存底层采样器。"""
        self.sampler = sampler

    def __getattr__(self, name):
        """将未定义的属性访问转发到底层采样器。"""
        return getattr(self.sampler, name)

    async def sample_async(self, *args, **kwargs):
        """异步采样后清空文本字段，让调用方从 token 解码。"""
        response = await self.sampler.sample_async(*args, **kwargs)
        for sequence in response.sequences:
            sequence.text = None
        return response


def datum_tensor(datum, key, *, device):
    """将 datum 的指定损失输入转换为目标设备上的张量。"""
    value = datum.loss_fn_inputs[key]
    array = value.to_numpy() if hasattr(value, "to_numpy") else value
    return torch.as_tensor(array, device=device)


def datum_logprobs(model, tokenizer, datum, *, chunk_size=64, image_processor=None):
    """对右移后的 Datum 计算逐 token logprob，保持 observation 的真实上下文。"""
    chunks = datum.model_input.chunks
    if all(hasattr(chunk, "tokens") for chunk in chunks):
        inputs = [token for chunk in chunks for token in chunk.tokens]
        targets = datum_tensor(datum, "target_tokens", device="cpu").tolist()
        return aligned_token_logprobs(model, inputs, targets, chunk_size=chunk_size)
    inputs = model_input_to_hf(
        datum.model_input, tokenizer, image_processor, next(model.parameters()).device
    )
    targets = datum_tensor(
        datum, "target_tokens", device=inputs["input_ids"].device
    ).long()
    input_ids = inputs.pop("input_ids").reshape(-1)
    return aligned_token_logprobs(
        model, input_ids, targets, model_inputs=inputs, chunk_size=chunk_size
    )


def make_run_config(args, model, **extra):
    """在输出目录写入 run_config.json，并返回同一份配置字典。"""
    if not getattr(args, "output_dir", None):
        args.output_dir = Path("outputs") / f"{args.chapter}-torch"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if getattr(args, "project_name", None):
        args.swanlab_project = args.project_name
    args.swanlab_workspace = getattr(args, "swanlab_workspace", None)
    args.swanlab_logdir = getattr(args, "swanlab_logdir", None)
    config = jsonable(
        {
            **vars(args),
            "execution_backend": "torch",
            "model_revision_resolved": getattr(model.config, "_commit_hash", None),
            **extra,
        }
    )
    (args.output_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n"
    )
    return config


def load_optimizer_state(optimizer, directory):
    """从目录中的 training_state.pt 恢复优化器和 Torch 随机数状态。

    返回完整状态字典。调用方决定是否用其中的轮次计数续训。
    """
    state = torch.load(
        Path(directory) / "training_state.pt", map_location="cpu", weights_only=False
    )
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng_state"])
    if torch.cuda.is_available() and state.get("cuda_rng_state_all"):
        torch.cuda.set_rng_state_all(state["cuda_rng_state_all"])
    return state


def append_jsonl(path, values):
    """将记录逐行追加到 UTF-8 JSONL 文件。"""
    with Path(path).open("a", encoding="utf-8") as stream:
        for value in values:
            stream.write(json.dumps(jsonable(value), ensure_ascii=False) + "\n")
