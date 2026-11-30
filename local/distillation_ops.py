# 蒸馏与稀疏 SFT 共用的 teacher / 目标函数 / 计数逻辑。
#
# 数据选择、prompt、teacher 路由、日志字段和训练循环留在章节目录。

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import transformers
from peft import PeftConfig

from local.sampling import add_generation_batch_args, bind_generation_batch
from local.torch_runtime import aligned_token_logprobs, load_adapter, load_base_model

# 章内专属的层契约（248 层名字表、固定 revision 等）不进共享层；这里只保留
# ``--target-modules`` 的默认值，与 local.torch_runtime.TARGET_MODULES 同集合，
# 顺序按 OPD 章原有写法。
_DEFAULT_LORA_MODULES = (
    "q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,"
    "out_proj,gate_proj,up_proj,down_proj"
)

__all__ = [
    "BaseTeacher",
    "datum_arrays",
    "datum_logprobs",
    "load_teacher",
    "objective_terms",
    "source_args",
    "supervised_count",
]


def source_args(
    source, chapter: str, argv=None, *, extra=None, teacher=True, policy=True
):
    """沿用所给章节脚本的参数和校验，只增加本机执行所需的选项。"""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--device", default="cuda:0")
    if teacher:
        parser.add_argument("--teacher-device", default=None)
        parser.add_argument(
            "--teacher-devices",
            default=None,
            help="多 rank 时逐 rank 指定 teacher 设备，逗号分隔",
        )
        parser.add_argument("--teacher-device-map", default=None)
        parser.add_argument(
            "--teacher-max-memory",
            default=None,
            help='JSON，如 {"1":"22GiB","2":"22GiB","cpu":"100GiB"}',
        )
        parser.add_argument("--teacher-revision", default=None)
    else:
        parser.set_defaults(
            teacher_device=None,
            teacher_devices=None,
            teacher_device_map=None,
            teacher_max_memory=None,
            teacher_revision=None,
        )
    parser.add_argument("--revision", default=None)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--target-modules", default=_DEFAULT_LORA_MODULES)
    parser.add_argument("--microbatch-size", type=int, default=1)
    parser.add_argument("--logprob-chunk-size", type=int, default=64)
    parser.add_argument(
        "--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--adam-eps", type=float, default=1e-12)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    if policy:
        parser.add_argument("--clip-ratio", type=float, default=0.2)
    else:
        parser.set_defaults(clip_ratio=0.2)
    parser.add_argument(
        "--loss-reduction", choices=("sum", "token_mean"), default="sum"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs") / f"{chapter}-torch"
    )
    parser.add_argument("--swanlab-logdir", type=Path, default=None)
    if extra is not None:
        extra(parser)
    if policy:
        add_generation_batch_args(parser)
    values = list(sys.argv[1:] if argv is None else argv)
    execution, rest = parser.parse_known_args(values)
    if "--help" in rest or "-h" in rest:
        print("\n本地执行参数：")
        parser.print_help()
        print("\n章节脚本实验参数：")
    old_argv = sys.argv
    try:
        sys.argv = [source.__file__, *rest]
        args = source.parse_args()
    finally:
        sys.argv = old_argv
    for key, value in vars(execution).items():
        setattr(args, key, value)
    if hasattr(args, "student_state_path"):
        checkpoint = Path(args.student_state_path)
        checkpoint = checkpoint.parent if checkpoint.is_file() else checkpoint
        candidates = [
            checkpoint / "adapter_config.json",
            checkpoint / "adapter" / "adapter_config.json",
            checkpoint / "huggingface" / "adapter_config.json",
        ]
        adapter_config = next((path for path in candidates if path.is_file()), None)
        if adapter_config is None:
            raise FileNotFoundError(
                f"checkpoint 中没有 adapter_config.json：{checkpoint}"
            )
        adapter = json.loads(adapter_config.read_text(encoding="utf-8"))
        args.base_model = adapter["base_model_name_or_path"]
        args.lora_rank = adapter["r"]
        args.lora_alpha = adapter["lora_alpha"]
        if args.revision is None:
            args.revision = adapter.get("revision")
        # 从已有 adapter 继续训练：沿用它的基座与 LoRA 设置，优化器状态重新初始化。
        modules = adapter["target_modules"]
        args.target_modules = modules if isinstance(modules, str) else ",".join(modules)
        args.student_adapter_path = str(adapter_config.parent)
    args.chapter = chapter
    args.teacher_device_explicit = args.teacher_device is not None
    args.teacher_device = args.teacher_device or args.device
    args.lora_alpha = args.lora_rank if args.lora_alpha is None else args.lora_alpha
    if not getattr(args, "train_unembed", True):
        args.target_modules = ",".join(
            name for name in map(str.strip, args.target_modules.split(","))
            if name and name != "lm_head"
        )
    args.run_name = (
        getattr(args, "run_name", None)
        or getattr(args, "swanlab_name", None)
        or getattr(args, "experiment_name", None)
        or args.output_dir.name
    )
    # 未指定时保持 None，交给 SwanLab 读取 SWANLAB_MODE；显式启动配置可选 online。
    args.swanlab_mode = getattr(args, "swanlab_mode", None)
    if not getattr(args, "swanlab", True):
        args.swanlab_mode = "disabled"
    args.swanlab_workspace = getattr(args, "swanlab_workspace", None)
    for name in ("microbatch_size", "logprob_chunk_size", "lora_alpha"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} 必须大于 0")
    if not 0 <= args.clip_ratio < 1:
        raise ValueError("--clip-ratio 必须在 [0, 1) 内")
    return bind_generation_batch(args, chapter) if policy else args


def load_teacher(base_model, adapter_path, args):
    """加载并冻结教师模型，返回模型和 tokenizer。

    可传本地 PEFT 适配器。自动分配权重只支持单 rank；多 rank 可逐 rank 指定设备。
    """
    base_model = base_model or args.base_model
    world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1 and args.teacher_device_map:
        raise ValueError(
            "多 rank 时用 --teacher-devices 为每个 rank 分配独立 teacher 卡；teacher 自动分片请使用 NPROC_PER_NODE=1"
        )
    if args.teacher_devices is not None:
        devices = [value.strip() for value in args.teacher_devices.split(",")]
        if len(devices) != world:
            raise ValueError(f"--teacher-devices 需填写 {world} 个设备")
        if any(not device for device in devices):
            raise ValueError("--teacher-devices 的每个设备都必须填写")
        args.teacher_device = devices[rank]
    elif world > 1 and args.teacher_device_explicit and args.teacher_device != "cpu":
        raise ValueError(
            "多 rank 独立 teacher 请设置 --teacher-devices cuda:2,cuda:3 等逐 rank 设备列表"
        )
    elif not args.teacher_device_explicit:
        args.teacher_device = args.device

    if adapter_path and str(adapter_path).startswith("trio://"):
        raise ValueError("本地 teacher-model-path 请填写 PEFT adapter 目录")
    if adapter_path:
        # Adapter 绑定自己的基座；默认 teacher 名称不能覆盖保存时的模型身份。
        adapter_config = PeftConfig.from_pretrained(adapter_path)
        base_model = adapter_config.base_model_name_or_path or base_model
        if args.teacher_revision is None:
            args.teacher_revision = adapter_config.revision
    if args.teacher_device_map:
        config = transformers.AutoConfig.from_pretrained(
            base_model, revision=args.teacher_revision
        )
        model_class = transformers.AutoModelForCausalLM
        if config.model_type in {"qwen3_5", "qwen3_5_moe"}:
            model_class = (
                getattr(transformers, "AutoModelForMultimodalLM", None)
                or transformers.AutoModelForImageTextToText
            )
        memory = (
            json.loads(args.teacher_max_memory) if args.teacher_max_memory else None
        )
        if memory:
            memory = {
                int(key) if key.isdigit() else key: value
                for key, value in memory.items()
            }
        model = model_class.from_pretrained(
            base_model,
            revision=args.teacher_revision,
            config=config,
            dtype=getattr(torch, args.dtype),
            device_map=args.teacher_device_map,
            max_memory=memory,
            attn_implementation="sdpa",
        )
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            base_model,
            revision=getattr(config, "_commit_hash", None) or args.teacher_revision,
        )
    else:
        model, tokenizer = load_base_model(
            base_model, args.teacher_revision, args.teacher_device, args.dtype
        )
    if adapter_path:
        model = load_adapter(model, adapter_path, is_trainable=False)
    model.eval()
    args.resolved_teacher_base_model = base_model
    args.resolved_teacher_revision = (
        getattr(model.config, "_commit_hash", None) or args.teacher_revision
    )
    args.teacher_parameter_dtype = str(next(model.parameters()).dtype)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, tokenizer


class BaseTeacher:
    """同一模型的固定 base teacher：打分时暂时禁用 student adapter。"""

    def __init__(self, sampler, model):
        """保存共用的采样器和带学生 adapter 的模型。"""
        self.sampler, self.model = sampler, model

    def get_tokenizer(self):
        """返回采样器使用的 tokenizer。"""
        return self.sampler.get_tokenizer()

    def compute_logprobs(self, *args, **kwargs):
        """暂时禁用学生 adapter，计算输入 token 的教师 logprob。"""
        with self.model.disable_adapter():
            return self.sampler.compute_logprobs(*args, **kwargs)

    def completion_logprobs(self, prompt, completion_start):
        """禁用学生 adapter，只计算回答起点之后的教师 logprob。"""
        with self.model.disable_adapter():
            return self.sampler.completion_logprobs(prompt, completion_start)

    async def compute_logprobs_async(self, *args, **kwargs):
        """用异步接口返回基础模型对输入 token 的教师 logprob。"""
        # 本地 forward 在返回前完成；不让不同 adapter 状态跨越 await。
        with self.model.disable_adapter():
            return await self.sampler.compute_logprobs_async(*args, **kwargs)

    async def completion_logprobs_async(self, prompt, completion_start):
        """在禁用学生 adapter 的期间直接取出回答 token 的教师 logprob。"""
        # 本地 forward 在返回前完成；不让不同 adapter 状态跨越 await。
        with self.model.disable_adapter():
            return self.sampler.completion_logprobs(prompt, completion_start).result()

    local_completion_logprobs = completion_logprobs
    local_completion_logprobs_async = completion_logprobs_async


def datum_arrays(datum):
    """读取具有 model_input 和 loss_fn_inputs 的 Datum 对象。

    返回 (token ID 列表, 损失输入字典)，字典保留原字段名，各字段值为 Python 列表。
    model_input 通过 to_ints() 或按 chunks 顺序提取 token ID。
    本函数只转换容器，不移位、筛选或校验位置对齐。调用方负责让各损失字段
    与输入位置逐项对应，包括各位置要预测的 target_tokens 及同位置的权重或旧 logprob。
    """

    def values(value):
        """解包字段值，并用张量转换接口或迭代结果生成 Python 列表。"""
        if hasattr(value, "data") and not isinstance(value, (list, tuple)):
            value = value.data
        return value.tolist() if hasattr(value, "tolist") else list(value)

    model_input = datum.model_input
    if hasattr(model_input, "to_ints"):
        inputs = model_input.to_ints()
    else:
        inputs = [token for chunk in model_input.chunks for token in chunk.tokens]
    fields = {key: values(value) for key, value in datum.loss_fn_inputs.items()}
    return list(inputs), fields


def objective_terms(logprobs, fields, *, loss_fn, clip_ratio=0.2):
    """用当前 logprob 和同位置的损失字段计算逐 token 损失。

    交叉熵读取 weights，重要性采样和 PPO 读取旧 logprob 与 advantage。
    调用方负责归约，并在分批前确定分母。
    """
    if loss_fn == "cross_entropy":
        weights = torch.as_tensor(
            fields["weights"], device=logprobs.device, dtype=logprobs.dtype
        )
        return -logprobs * weights
    old = torch.as_tensor(
        fields["logprobs"], device=logprobs.device, dtype=logprobs.dtype
    )
    advantages = torch.as_tensor(
        fields["advantages"], device=logprobs.device, dtype=logprobs.dtype
    )
    ratio = torch.exp(logprobs - old)
    if loss_fn == "importance_sampling":
        return -ratio * advantages
    if loss_fn == "ppo":
        return -torch.minimum(
            ratio * advantages, ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantages
        )
    raise ValueError(f"Unknown loss: {loss_fn}")


def supervised_count(datums):
    """计算监督损失的归一化权重。

    每条 datum 提供 weights 时累加权重。否则统计旧 logprob 或 advantage 非零的位置。
    """
    count = 0.0
    for datum in datums:
        _, fields = datum_arrays(datum)
        if "weights" in fields:
            count += sum(fields["weights"])
        else:
            count += sum(
                old != 0 or advantage != 0
                for old, advantage in zip(
                    fields["logprobs"], fields["advantages"], strict=True
                )
            )
    return count


def datum_logprobs(model, datum, chunk_size):
    """返回所选位置的 logprob 和同位置的损失字段。主干网络仍读取完整上下文。"""
    inputs, fields = datum_arrays(datum)
    if "weights" in fields:
        positions = [
            index for index, value in enumerate(fields["weights"]) if value != 0
        ]
    else:
        positions = [
            index
            for index, (old, advantage) in enumerate(
                zip(fields["logprobs"], fields["advantages"], strict=True)
            )
            if old != 0 or advantage != 0
        ]
    if not positions and "advantages" in fields:
        # 零 advantage 的整条轨迹仍参与本轮 Adam 更新；保留一条零梯度计算图。
        positions = [0]
    if not positions:
        raise ValueError("Datum 没有有效训练位置")
    logprobs = aligned_token_logprobs(
        model,
        inputs,
        fields["target_tokens"],
        positions=positions,
        chunk_size=chunk_size,
    )
    selected = {
        key: [values[index] for index in positions] for key, values in fields.items()
    }
    return logprobs, selected
