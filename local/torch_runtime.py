import argparse
import json
import os
import random
import sys
from contextlib import contextmanager, nullcontext
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import peft
import torch
import torch.nn.functional as F
import transformers
from peft import LoraConfig, PeftConfig, PeftModel, TaskType, get_peft_model
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint

from local.generation_batch import add_generation_batch_args, bind_generation_batch
from local.multimodal import model_input_to_hf
from local.tracking import add_tracking_args
from local.upstream import UPSTREAM_COMMIT, load_module, parse_original_args

# 本仓公开分支的基线提交，写进 run_config 便于核对本地代码版本。
LOCAL_REPO_BASE_COMMIT = "22ebde3d5299736cbeb0cdf2dc3b9d6677bcd6ae"
TUTORIAL_REPO = "Datawhale Agentic RL Lab"


def add_runtime_args(parser, *, chapter):
    """只集中重复的 argparse 选项；章节直接添加自己的算法选项。"""
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--revision", default=None, help="正式实验应固定模型 commit")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument(
        "--lora-alpha", type=int, default=None, help="本地默认等于 rank"
    )
    parser.add_argument(
        "--target-modules",
        "--lora-target-modules",
        dest="lora_target_modules",
        default=TARGET_MODULES,
    )
    parser.add_argument("--steps", "--max-steps", dest="max_steps", type=int)
    parser.add_argument(
        "--batch-size", "--groups-per-step", dest="groups_per_step", type=int
    )
    parser.add_argument("--group-size", type=int)
    parser.add_argument("--max-prompt-tokens", type=int, default=None)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--adam-eps", type=float, default=1e-12)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--microbatch-size", type=int, default=1)
    add_generation_batch_args(parser)
    parser.add_argument("--logprob-chunk-size", type=int, default=64)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs")
        / (chapter + "-torch-" + datetime.now().strftime("%Y%m%d-%H%M%S")),
    )
    parser.set_defaults(chapter=chapter, strict_lora_targets=True)
    add_tracking_args(parser, chapter=chapter)


def validate_runtime_args(parser, args, *, require_unit_sampling=False):
    """校验运行参数并补全 LoRA alpha；需要同分布时限制采样参数。"""
    positive_fields = (
        "max_steps",
        "groups_per_step",
        "group_size",
        "max_tokens",
        "lora_rank",
        "microbatch_size",
        "generation_physical_batch_size",
        "logprob_chunk_size",
    )
    for name in positive_fields:
        if getattr(args, name) is None or getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} 必须提供且为正")
    if args.group_size < 2 or not args.lora_target_modules:
        parser.error("需要 group-size >= 2，并显式提供本地 LoRA 目标模块")
    args.lora_alpha = args.lora_rank if args.lora_alpha is None else args.lora_alpha
    if args.lora_alpha < 1 or args.save_every < 0:
        parser.error("lora-alpha 必须为正，save-every 必须非负")
    if args.max_prompt_tokens is not None and args.max_prompt_tokens < 1:
        parser.error("max-prompt-tokens 必须为正")
    if (
        args.temperature < 0
        or not 0 < args.top_p <= 1
        or (args.top_k != -1 and args.top_k < 1)
    ):
        parser.error("需要 temperature >= 0、0 < top-p <= 1、top-k 为 -1 或正整数")
    # GRPO 的旧 logprob 来自采样分布，更新端按原模型分布计算 logprob。
    # 使用单位温度和完整词表，使两者采用相同分布。
    if require_unit_sampling and (args.temperature, args.top_p, args.top_k) != (
        1.0,
        1.0,
        -1,
    ):
        parser.error(
            "本章只在 temperature=1、top-p=1、top-k=-1 下保证采样分布与更新端 logprob 同分布；"
            "放宽这三个值要同时让 target_token_logprobs 套用相同的 logits 过滤器"
        )
    if (
        args.learning_rate <= 0
        or args.adam_eps <= 0
        or args.weight_decay < 0
        or not 0 <= args.beta1 < 1
        or not 0 <= args.beta2 < 1
    ):
        parser.error("优化器参数无效")
    return args


def load_base_model(base_model, revision, device, dtype):
    """检查设备和精度，加载对应基座模型与 tokenizer 并返回二者。"""
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请检查 NVIDIA 驱动和 PyTorch 的 CUDA 版本")
    if target.type == "cpu" and dtype != "float32":
        raise ValueError("显式 CPU 模型运行请使用 --dtype float32")
    if (
        target.type == "cuda"
        and dtype == "bfloat16"
        and not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("当前 CUDA 设备不支持 BF16")
    config = transformers.AutoConfig.from_pretrained(base_model, revision=revision)
    if config.model_type in {"qwen3_5", "qwen3_5_moe"}:
        model_class = getattr(
            transformers, "AutoModelForMultimodalLM", None
        ) or getattr(transformers, "AutoModelForImageTextToText", None)
        if model_class is None:
            raise RuntimeError("Transformers 版本缺少 Qwen3.5 多模态自动模型类")
    else:
        model_class = transformers.AutoModelForCausalLM
    model = model_class.from_pretrained(
        base_model,
        revision=revision,
        config=config,
        dtype=getattr(torch, dtype),
        attn_implementation="sdpa",
    ).to(target)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        base_model, revision=getattr(config, "_commit_hash", None) or revision
    )
    model.config.use_cache = False
    model.eval()  # 关闭 dropout，不关闭 autograd。
    return model, tokenizer


def attach_lora(model, rank, alpha, target_modules, *, strict=True):
    """按线性层名称挂载 LoRA，返回模型和匹配层；strict 模式拒绝缺失目标。"""
    suffixes = {s.strip() for s in target_modules.split(",") if s.strip()}
    multimodal = model.config.model_type in {"qwen3_5", "qwen3_5_moe"}
    targets = [
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and name.rsplit(".", 1)[-1] in suffixes
        and (not multimodal or "language_model" in name.split(".") or name == "lm_head")
    ]
    missing = suffixes - {name.rsplit(".", 1)[-1] for name in targets}
    if not targets or (strict and missing):
        raise ValueError(
            f"LoRA 文本线性层未匹配：{sorted(missing)}；请检查 model.named_modules()"
        )
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=rank,
            lora_alpha=alpha,
            lora_dropout=0.0,
            bias="none",
            target_modules=targets,
            revision=getattr(model.config, "_commit_hash", None),
        ),
    )
    model.train()
    # RL 前向和采样使用同一确定性策略；仍启用训练态的 activation checkpoint。
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    return model, targets


def _hidden_and_head(model, model_inputs):
    """Qwen/Llama 等 HF 因果模型：先运行主干网络，再按需投影词表。"""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(base, "model", None)
    head = (
        base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else None
    )
    if backbone is not None and head is not None:
        outputs = backbone(**model_inputs, use_cache=False, return_dict=True)
        if hasattr(outputs, "last_hidden_state"):
            return outputs.last_hidden_state, head
        raise TypeError("模型主干网络需要返回 last_hidden_state")
    # 小型自定义模型可直接返回 logits；官方 Qwen 模型走上面的分块路径。
    outputs = model(**model_inputs, use_cache=False, return_dict=True)
    return outputs.logits, None


def aligned_token_logprobs(
    model, input_ids, target_tokens, *, positions=None, model_inputs=None, chunk_size=64
):
    """计算每个输入位置对应的指定 target 的 logprob，可直接保留反向图。

    input_ids 和 target_tokens 等长，调用方负责右移。例如输入 [BOS,a,b]
    对应 target [a,b,c]。JEV 可以在 marker 位置指定 A/B 作为独立 target。
    positions 只选择需要监督的位置；图像 patch 和工具观察可由 mask 排除。

    主干网络只运行一次，lm_head 与 FP32 交叉熵一起分块重算，因此不会
    持有整条序列的 [length, vocabulary] logits。PEFT 当前启用的 lm_head
    也从原模型取得，其 LoRA 参数继续参与反向。
    """
    if chunk_size < 1:
        raise ValueError("chunk_size 必须为正")
    device = next(model.parameters()).device
    ids = torch.as_tensor(input_ids, dtype=torch.long, device=device).reshape(1, -1)
    targets = torch.as_tensor(target_tokens, dtype=torch.long, device=device).reshape(
        -1
    )
    if ids.numel() == 0 or ids.numel() != targets.numel():
        raise ValueError("input_ids 和 target_tokens 必须非空且等长")
    selected = (
        torch.arange(targets.numel(), device=device)
        if positions is None
        else torch.as_tensor(positions, dtype=torch.long, device=device).reshape(-1)
    )
    if selected.numel() == 0:
        return torch.empty(0, device=device, dtype=torch.float32)
    if int(selected.min()) < 0 or int(selected.max()) >= targets.numel():
        raise ValueError("positions 超出输入长度")
    inputs = dict(model_inputs or {})
    if "input_ids" in inputs:
        if inputs["input_ids"].shape != ids.shape or not torch.equal(
            inputs["input_ids"].to(device), ids
        ):
            raise ValueError("model_inputs 里的 input_ids 与传入的 input_ids 不一致")
    else:
        inputs["input_ids"] = ids
    inputs.setdefault("attention_mask", torch.ones_like(ids))
    inputs.pop("use_cache", None)
    inputs.pop("return_dict", None)
    hidden, head = _hidden_and_head(model, inputs)
    selected = selected.to(hidden.device)
    features = hidden[0].index_select(0, selected)
    wanted = targets.to(hidden.device).index_select(0, selected)

    return _score_selected_features(head, features, wanted, chunk_size)


def _score_selected_features(head, features, labels, chunk_size):
    """分块计算目标标签的 logprob；启用梯度时重算各块。"""
    def score(values, labels):
        """将特征投影为 logits，返回各标签的 logprob。"""
        logits = head(values) if head is not None else values
        return -F.cross_entropy(
            logits.float(), labels.to(logits.device), reduction="none"
        )

    chunks = []
    for start in range(0, len(labels), chunk_size):
        values, selected_labels = (
            features[start : start + chunk_size],
            labels[start : start + chunk_size],
        )
        if torch.is_grad_enabled():
            chunks.append(checkpoint(score, values, selected_labels, use_reentrant=False))
        else:
            chunks.append(score(values, selected_labels))
    return torch.cat(chunks)


def _batched_text_target_logprobs(model, samples, pad_token_id, chunk_size):
    """左填充文本样本并分块打分，按样本返回回答 token 的 logprob。"""
    device = next(model.parameters()).device
    rows = [sample.prompt_tokens + sample.completion_tokens[:-1] for sample in samples]
    starts = [len(sample.prompt_tokens) - 1 for sample in samples]
    width = max(len(row) for row in rows)
    input_ids = torch.full(
        (len(rows), width), pad_token_id, dtype=torch.long, device=device
    )
    attention_mask = torch.zeros_like(input_ids)
    position_ids = torch.zeros_like(input_ids)
    offsets = []
    for row_index, row in enumerate(rows):
        length = len(row)
        offset = width - length
        offsets.append(offset)
        input_ids[row_index, offset:] = torch.as_tensor(
            row, dtype=torch.long, device=device
        )
        attention_mask[row_index, offset:] = 1
        position_ids[row_index, offset:] = torch.arange(
            length, dtype=torch.long, device=device
        )

    hidden, head = _hidden_and_head(
        model,
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            # Qwen3.5 的线性注意力只接受左填充；四轴位置编号让每行
            # 非填充 token 与逐条原生前向的 0..length-1 位置严格对应。
            "position_ids": position_ids.unsqueeze(0).expand(4, -1, -1),
        },
    )
    features = []
    labels = []
    lengths = []
    for row_index, (sample, start, offset) in enumerate(
        zip(samples, starts, offsets, strict=True)
    ):
        completion = torch.as_tensor(
            sample.completion_tokens, dtype=torch.long, device=hidden.device
        )
        positions = torch.arange(
            offset + start,
            offset + start + completion.numel(),
            dtype=torch.long,
            device=hidden.device,
        )
        features.append(hidden[row_index].index_select(0, positions))
        labels.append(completion)
        lengths.append(completion.numel())
    scored = _score_selected_features(
        head, torch.cat(features, dim=0), torch.cat(labels, dim=0), chunk_size
    )
    result = []
    offset = 0
    for length in lengths:
        result.append(scored[offset : offset + length])
        offset += length
    return result


def target_token_logprobs(
    model, samples, pad_token_id, chunk_size=64, physical_batch_size=1
):
    """返回各条 completion 的 logprob；物理分批不改变章节的损失分母。"""
    if not samples or any(
        not s.prompt_tokens or not s.completion_tokens for s in samples
    ):
        raise ValueError("需要非空 prompt 和 completion")
    if physical_batch_size < 1:
        raise ValueError("physical_batch_size 必须为正")
    result = []
    for offset in range(0, len(samples), physical_batch_size):
        physical_batch = samples[offset : offset + physical_batch_size]
        if len(physical_batch) > 1 and all(
            not getattr(sample, "model_inputs", None) for sample in physical_batch
        ):
            # 文本章节以左填充组成物理矩阵；每条回答仍选取原有的右移 token。
            result.extend(
                _batched_text_target_logprobs(
                    model, physical_batch, pad_token_id, chunk_size
                )
            )
            continue
        for sample in physical_batch:
            start = len(sample.prompt_tokens) - 1
            inputs = sample.prompt_tokens + sample.completion_tokens[:-1]
            targets = [0] * start + sample.completion_tokens
            result.append(
                aligned_token_logprobs(
                    model,
                    inputs,
                    targets,
                    positions=range(start, len(targets)),
                    model_inputs=getattr(sample, "model_inputs", None),
                    chunk_size=chunk_size,
                )
            )
    return result


def save_checkpoint(
    model,
    tokenizer,
    optimizer,
    folder,
    *,
    outer_step,
    optimizer_updates,
    data_cursor_consumed,
):
    """暂存并保存 adapter、tokenizer 和训练状态；目标已存在时拒绝覆盖。"""
    folder.parent.mkdir(parents=True, exist_ok=True)
    if folder.exists():
        raise FileExistsError(folder)
    revision = getattr(model.config, "_commit_hash", None)
    if revision and hasattr(model, "peft_config"):
        model.peft_config["default"].revision = revision
    with TemporaryDirectory(dir=folder.parent, prefix=f".{folder.name}-") as staging:
        staged = Path(staging) / folder.name
        model.save_pretrained(staged, safe_serialization=True)
        tokenizer.save_pretrained(staged)
        torch.save(
            dict(
                optimizer=optimizer.state_dict(),
                outer_step=outer_step,
                optimizer_updates=optimizer_updates,
                data_cursor_consumed=data_cursor_consumed,
                torch_rng_state=torch.get_rng_state(),
                cuda_rng_state_all=(
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
                ),
            ),
            staged / "training_state.pt",
        )
        staged.rename(folder)
    print(f"已保存 PEFT adapter 与训练状态：{folder}", flush=True)
    return {"state": str(folder / "training_state.pt"), "sampler_weights": str(folder)}


class AdapterLoadError(RuntimeError):
    """磁盘上的 PEFT adapter 没有被完整读回当前模型。"""


def _adapter_name_free(name, model):
    """磁盘键名不带 adapter 名（``.default.`` 是 PEFT 运行期加上的），这里统一两边的键名。"""
    for adapter_name in sorted(
        getattr(model, "peft_config", {}), key=len, reverse=True
    ):
        name = name.replace(f".{adapter_name}.", ".")
    return name


def adapter_lora_tensors(model):
    """当前模型侧的 LoRA 张量；键名与 ``adapter_model.safetensors`` 中的键一一对应。"""
    return {
        _adapter_name_free(name, model): parameter
        for name, parameter in model.named_parameters()
        if ".lora_" in name
    }


def _checkpoint_lora_tensors(adapter_path):
    """只读磁盘上的 LoRA 张量；tied embedding 之类的 base_layer 副本不算 adapter 权重。"""
    path = Path(adapter_path)
    shards = sorted(path.glob("adapter_model*.safetensors"))
    tensors = {}
    if shards:
        for shard in shards:
            with safe_open(str(shard), framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    if ".lora_" in key:
                        tensors[key] = handle.get_tensor(key)
        return tensors
    for shard in sorted(path.glob("adapter_model*.bin")):
        state = torch.load(str(shard), map_location="cpu", weights_only=True)
        tensors.update({key: value for key, value in state.items() if ".lora_" in key})
    return tensors


def verify_adapter_loaded(model, adapter_path, *, sample=3):
    """逐元素核对磁盘与当前模型的每个 LoRA 张量；不匹配就抛出错误，不只是一个警告。

    返回核对统计，供检查脚本和 run_config 记录；``strict`` 加载路径上任何缺键、
    多键或元素不等都会抛出 :class:`AdapterLoadError`，避免「基座照跑、adapter 静默为空」。
    """
    disk = _checkpoint_lora_tensors(adapter_path)
    live = adapter_lora_tensors(model)
    if not disk:
        raise AdapterLoadError(f"{adapter_path} 中没有 LoRA 张量，无法核对加载结果")
    missing = sorted(set(disk) - set(live))
    extra = sorted(set(live) - set(disk))
    mismatched = []
    for name, tensor in disk.items():
        parameter = live.get(name)
        if parameter is None:
            continue
        reference = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
        actual = (
            parameter.detach().to(device="cpu", dtype=torch.float32).contiguous()
        )
        if reference.shape != actual.shape or not torch.equal(reference, actual):
            mismatched.append(name)
    nonzero_disk = int(sum(torch.count_nonzero(tensor) for tensor in disk.values()))
    nonzero_live = int(
        sum(torch.count_nonzero(live[name]) for name in disk if name in live)
    )
    matched = len(disk) - len(missing) - len(mismatched)
    if (
        missing
        or extra
        or mismatched
        or matched != len(disk)
        or nonzero_disk != nonzero_live
    ):
        hint = ""
        disk_multimodal = sum(".language_model." in name for name in disk)
        live_multimodal = sum(".language_model." in name for name in live)
        if disk_multimodal and not live_multimodal:
            hint = (
                "；磁盘键带 language_model 而当前模型没有该子模块——基座被当作文本模型加载了，"
                "请用 local.torch_runtime.load_base_model 建基座（Qwen3.5 需多模态类）"
            )
        raise AdapterLoadError(
            f"adapter 未完整读回：{matched}/{len(disk)} 个张量逐元素相等，"
            f"缺失 {len(missing)}、多余 {len(extra)}、不一致 {len(mismatched)}，"
            f"非零元素 {nonzero_live}/{nonzero_disk}；"
            f"样例 缺失={missing[:sample]} 多余={extra[:sample]} 不一致={mismatched[:sample]}{hint}"
        )
    return {
        "tensors": len(disk),
        "matched": matched,
        "nonzero_saved": nonzero_disk,
        "nonzero_loaded": nonzero_live,
    }


def load_adapter(model, adapter_path, *, is_trainable=False, strict=True, **kwargs):
    """从本地目录加载并返回 PEFT 模型。

    strict 模式只逐元素核对 LoRA 张量。其他 PEFT 类型仍可加载，但不做张量核对。
    """
    path = Path(adapter_path)
    if not path.is_dir() or not (path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"adapter 目录缺少 adapter_config.json：{path}")
    config = PeftConfig.from_pretrained(str(path))
    model = PeftModel.from_pretrained(
        model, str(path), is_trainable=is_trainable, **kwargs
    )
    adapter_type = str(getattr(config.peft_type, "value", config.peft_type))
    if strict and adapter_type != "LORA":
        # 本仓只产出 LoRA；其它 PEFT 类型没有 lora_* 键，不在这里做逐元素核对。
        print(
            f"已加载 PEFT adapter，未做张量核对：{path}（类型={adapter_type}）",
            flush=True,
        )
    elif strict:
        report = verify_adapter_loaded(model, path)
        print(
            f"已加载 PEFT adapter：{path} "
            f"（张量={report['tensors']} 完全相等={report['matched']} "
            f"保存非零={report['nonzero_saved']} "
            f"载入非零={report['nonzero_loaded']}）",
            flush=True,
        )
    else:
        print(f"已加载 PEFT adapter，未核对：{path}", flush=True)
    return model


def write_run_config(
    args, model, lora_targets, *, dataset_size=None, effective_steps=None
):
    """保存可核对的环境与参数；不加载模型、不控制训练流程。"""
    args.output_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    metadata.update(
        local_repo_base_commit=LOCAL_REPO_BASE_COMMIT,
        tutorial_repo=TUTORIAL_REPO,
        local_lora_target_names=lora_targets,
        trainable_parameters=sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        torch=torch.__version__,
        transformers=transformers.__version__,
        peft=peft.__version__,
        resolved_model_revision=getattr(model.config, "_commit_hash", None),
        sampling_logprobs="raw model logprobs",
        stop_token_handling="tutorial stop tokens retained",
        execution_backend="torch",
        dataset_size=dataset_size,
        effective_steps=effective_steps,
        run_name=args.run_name or args.output_dir.name,
        steps=args.max_steps,
        batch_size=args.groups_per_step,
    )
    try:
        metadata["swanlab_version"] = version("swanlab")
    except PackageNotFoundError:
        metadata["swanlab_version"] = None
    (args.output_dir / "run_config.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


def adapter_revision(adapter, requested_revision=None):
    """显式 revision 优先；否则恢复 adapter 保存的基座版本。"""
    if requested_revision is not None or not adapter:
        return requested_revision
    config = Path(adapter) / "adapter_config.json"
    if not config.is_file():
        return None
    return json.loads(config.read_text(encoding="utf-8")).get("revision")


def _restore_adapter_settings(args, adapter, *, revision_field="revision"):
    """续训和评测沿用 adapter 记录的基座、LoRA 配置；显式版本优先。"""
    requested = getattr(args, revision_field, None)
    if revision_field == "model_revision":
        requested = requested or getattr(args, "revision", None)
    explicit = getattr(args, f"{revision_field}_explicit", True)
    revision = adapter_revision(adapter, requested if explicit else None)
    revision = revision or requested
    setattr(args, revision_field, revision)
    if not adapter:
        return
    config_path = Path(adapter) / "adapter_config.json"
    if not config_path.is_file():
        return
    config = json.loads(config_path.read_text(encoding="utf-8"))
    args.base_model = config.get("base_model_name_or_path") or args.base_model
    if config.get("r") is not None:
        args.lora_rank = config["r"]
    if config.get("lora_alpha") is not None:
        args.lora_alpha = config["lora_alpha"]
    if config.get("target_modules") is not None:
        args.lora_target_modules = config["target_modules"]
        if hasattr(args, "target_modules"):
            args.target_modules = config["target_modules"]


# ---------------------------------------------------------------------------
# 环境章节（ALFWorld / AgentOPSD / TEMPO / Vision-GRPO）复用的入口：
# 在章节脚本的 parser 上补本地选项、保存本次实际参数，以及加载策略、
# Datum 展开、训练掩码与逐 token 打分。
# ---------------------------------------------------------------------------

TARGET_MODULES = (
    "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,"
    "in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj"
)
DEFAULT_TARGETS = TARGET_MODULES


def parse_chapter_args(
    chapter, *, entry="train.py", backend="torch", argv=None, local_options=None
):
    """在章节脚本的 parser 上添加设备与文件选项，直接保留实验默认值和校验。"""
    upstream = load_module(chapter, entry)

    def add_options(parser):
        """为章节解析器添加本地运行及后端选项。"""
        parser.description = f"{chapter} · {backend} 本地 GPU 运行"
        if "--model-path" in parser._option_string_actions:
            parser._option_string_actions["--model-path"].help = (
                "本地 PEFT adapter 目录；留空评测基座模型"
            )
        parser.add_argument("--device", default="cuda:0")
        parser.add_argument(
            "--dtype", choices=["bfloat16", "float32"], default="bfloat16"
        )
        parser.add_argument("--revision", default=None)
        parser.add_argument("--lora-alpha", type=int, default=None)
        parser.add_argument("--lora-target-modules", default=TARGET_MODULES)
        parser.add_argument("--adam-eps", type=float, default=1e-12)
        parser.add_argument(
            "--loss-reduction",
            choices=["sum", "token_mean"],
            default=None,
            required=entry == "train.py",
            help="整轮损失求和或按参与训练的 token 求平均",
        )
        parser.add_argument("--microbatch-size", type=int, default=1)
        parser.add_argument("--logprob-chunk-size", type=int, default=64)
        parser.add_argument(
            "--gradient-checkpointing",
            action=argparse.BooleanOptionalAction,
            default=True,
        )
        if backend == "verl":
            parser.add_argument("--optimizer-offload", action="store_true")
        else:
            parser.set_defaults(optimizer_offload=False)
        parser.add_argument("--adapter-path", type=Path, default=None)
        parser.add_argument(
            "--output-dir",
            type=Path,
            default=Path("outputs")
            / f"{chapter}-{backend}-{datetime.now():%Y%m%d-%H%M%S}",
        )
        parser.add_argument("--swanlab-workspace", default=None)
        parser.add_argument("--swanlab-logdir", type=Path, default=None)
        add_generation_batch_args(parser)
        parser.set_defaults(chapter=chapter, backend=backend)
        if local_options is not None:
            local_options(parser)

    args = parse_original_args(
        upstream, add_options, list(sys.argv[1:] if argv is None else argv)
    )
    if args.microbatch_size < 1 or args.logprob_chunk_size < 1:
        raise ValueError("microbatch-size 和 logprob-chunk-size 必须为正")
    if args.lora_alpha is not None and args.lora_alpha < 1:
        raise ValueError("lora-alpha 必须为正")
    if getattr(args, "grad_clip_norm", 0) < 0:
        raise ValueError("grad-clip-norm 不能为负数；0 表示关闭裁剪")
    if backend == "torch" and args.microbatch_size != 1:
        raise ValueError("本章 Torch 按完整轨迹逐条累积梯度，microbatch-size 使用 1")
    if not hasattr(args, "run_name"):
        args.run_name = getattr(args, "experiment_name", f"{chapter}-{backend}")
    if not hasattr(args, "seed"):
        args.seed = getattr(upstream, "EVAL_SEED", 42)
    if not hasattr(args, "lora_rank"):
        args.lora_rank = 32
    args.lora_alpha = args.lora_alpha or args.lora_rank
    if not getattr(args, "train_unembed", True):
        args.lora_target_modules = ",".join(
            name for name in args.lora_target_modules.split(",") if name != "lm_head"
        )
    if args.adapter_path is not None:
        args.model_path = str(args.adapter_path)
    return bind_generation_batch(args, chapter)


def prepare_output(args, **extra):
    """由 rank 0 新建输出目录，写入并返回运行配置。其他 rank 返回空字典。"""
    if int(os.environ.get("RANK", 0)) != 0:
        return {}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config["upstream_commit"] = UPSTREAM_COMMIT
    config["local_repo_base_commit"] = LOCAL_REPO_BASE_COMMIT
    config["tutorial_repo"] = TUTORIAL_REPO
    config.update(extra)
    (args.output_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return config


def load_policy(args, *, evaluation=False):
    """按 args.dtype 加载基础模型，并返回模型和 tokenizer。

    训练时加载或新建 LoRA。评测时可以直接使用基础模型。
    """
    torch.manual_seed(args.seed)
    adapter = getattr(args, "model_path", None) if evaluation else args.adapter_path
    _restore_adapter_settings(args, adapter)
    model, tokenizer = load_base_model(
        args.base_model, args.revision, args.device, args.dtype
    )
    # 图像 processor 和实验配置随后也使用实际加载的 commit。
    args.revision = getattr(model.config, "_commit_hash", None) or args.revision
    if adapter:
        model = load_adapter(model, str(adapter), is_trainable=not evaluation)
    elif not evaluation:
        targets = args.lora_target_modules
        if not getattr(args, "train_unembed", True):
            targets = ",".join(name for name in targets.split(",") if name != "lm_head")
        model, _ = attach_lora(
            model,
            args.lora_rank,
            args.lora_alpha or args.lora_rank,
            targets,
            strict=False,
        )
    if evaluation:
        model.eval()
    else:
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        if args.gradient_checkpointing:
            model.enable_input_require_grads()
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        else:
            # attach_lora 默认开启重算；显式关闭选项也要作用于新建的 adapter。
            model.gradient_checkpointing_disable()
    return model, tokenizer


def datum_fields(item):
    """读取 Datum 或包装对象的损失字段，解包张量或返回字段原值。"""
    datum = getattr(item, "datum", item)
    fields = {}
    for key, value in datum.loss_fn_inputs.items():
        if hasattr(value, "tolist"):
            value = value.tolist()
        elif hasattr(value, "data"):
            value = value.data
        fields[key] = value
    return fields


def training_mask(fields):
    """逐 token 返回布尔掩码。

    依次选用 loss_mask、completion_mask 或 action_mask。没有显式掩码时，
    有 weights 就按权重是否非零判断，否则看旧 logprob 或 advantage 是否非零。
    """
    for key in ("loss_mask", "completion_mask", "action_mask"):
        if key in fields:
            return [bool(value) for value in fields[key]]
    if "weights" in fields:
        return [value != 0 for value in fields["weights"]]
    return [
        old != 0 or adv != 0
        for old, adv in zip(fields["logprobs"], fields["advantages"], strict=True)
    ]


def loss_denominator(datums, reduction):
    """sum 取 1；token_mean 取整轮参与训练的 token 数。"""
    if reduction == "sum":
        return 1.0
    if reduction != "token_mean":
        raise ValueError(f"未知的损失归约方式: {reduction}")
    count = sum(sum(training_mask(datum_fields(item))) for item in datums)
    if count == 0:
        raise ValueError("没有参与训练的 token")
    return float(count)


def score_datum(model, tokenizer, item, *, processor=None, chunk_size=64):
    """仅打分参与训练的位置，返回 current、old、advantage 三个 Tensor。"""
    datum = getattr(item, "datum", item)
    fields = datum_fields(datum)
    device = next(model.parameters()).device
    inputs = model_input_to_hf(datum.model_input, tokenizer, processor, device)
    selected = [index for index, active in enumerate(training_mask(fields)) if active]
    current = aligned_token_logprobs(
        model,
        inputs["input_ids"][0],
        fields["target_tokens"],
        positions=selected,
        model_inputs=inputs,
        chunk_size=chunk_size,
    )
    old = torch.tensor(fields["logprobs"], dtype=torch.float32, device=current.device)[
        selected
    ]
    advantages = torch.tensor(
        fields["advantages"], dtype=torch.float32, device=current.device
    )[selected]
    return current, old, advantages


def seed_everything(seed):
    """固定 python / numpy / torch（含全部 CUDA 设备）随机流。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_student(args):
    """按本章参数建立 Student：基座 + 新 LoRA，或续训已有 adapter。

    返回 (model, tokenizer, optimizer, targets)。新建 LoRA 时，targets 是
    匹配的模块名。加载已有 adapter 时，targets 是可训练参数名。
    本函数新建优化器，调用方决定是否恢复保存的优化器状态。
    """
    model, tokenizer = load_base_model(
        args.base_model, args.revision, args.device, args.dtype
    )
    if hasattr(args, "student_adapter_path"):
        model = load_adapter(
            model, args.student_adapter_path, is_trainable=True
        )
        targets = sorted(
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        )
    else:
        model, targets = attach_lora(
            model, args.lora_rank, args.lora_alpha, args.target_modules, strict=False
        )
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    args.resolved_model_revision = (
        getattr(model.config, "_commit_hash", None) or args.revision
    )
    args.base_parameter_dtype = str(next(model.parameters()).dtype)
    args.adapter_parameter_dtypes = sorted(
        {
            str(parameter.dtype)
            for parameter in model.parameters()
            if parameter.requires_grad
        }
    )
    if args.resolved_model_revision:
        model.peft_config["default"].revision = args.resolved_model_revision
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()
    else:
        # attach_lora 默认启用 checkpoint，关闭选项也要覆盖这一初始化状态。
        model.gradient_checkpointing_disable()
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        betas=(getattr(args, "beta1", 0.9), getattr(args, "beta2", 0.95)),
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
    )
    return model, tokenizer, optimizer, targets


def snapshot_adapter(model):
    """返回可训练参数的 CPU 副本字典。分布式张量只复制当前 rank 的分片。"""
    return {
        name: (value.to_local() if hasattr(value, "to_local") else value)
        .detach()
        .cpu()
        .clone()
        for name, value in model.named_parameters()
        if value.requires_grad
    }


@contextmanager
def use_snapshot(model, snapshot):
    """采样期临时把 adapter 参数换成 snapshot，退出时回写当前参数。"""
    current = snapshot_adapter(model)
    parameters = dict(model.named_parameters())

    def restore(values):
        """将保存的参数值复制回本 rank 的分片或完整参数。"""
        # FSDP2 解码器参数仍为 DTensor；只回写本 rank 的 shard。
        # sampling_context 已展开的根参数则直接回写完整 Tensor。
        for name, value in values.items():
            parameter = parameters[name]
            local = (
                parameter.to_local() if hasattr(parameter, "to_local") else parameter
            )
            local.copy_(value)

    try:
        with torch.no_grad():
            restore(snapshot)
        yield
    finally:
        with torch.no_grad():
            restore(current)


def sampling_adapter_context(model, snapshot, sampler_refresh_steps):
    """选择采样期 adapter：严格 on-policy 时直接使用当前参数。"""
    if sampler_refresh_steps < 1:
        raise ValueError("sampler_refresh_steps 必须为正")
    # sampler_refresh_steps=1 表示本步 rollout 使用尚未 optimizer.step 的当前 Student。
    # 此时复制到 CPU、回写 snapshot 和恢复 current 都不会改变策略，只会增加传输。
    if sampler_refresh_steps == 1:
        return nullcontext()
    if snapshot is None:
        raise ValueError("sampler_refresh_steps 大于 1 时需要已有 adapter snapshot")
    return use_snapshot(model, snapshot)


def run_metadata(args, targets, **extra):
    """建立输出目录并写出本次实际参数；与 torch 侧 run_config 同名字段。"""
    if args.output_dir.exists():
        raise ValueError(
            f"输出目录已存在：{args.output_dir}；换一个新的 --output-dir，或先删除旧目录再运行"
        )
    args.output_dir.mkdir(parents=True)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        upstream_commit=UPSTREAM_COMMIT,
        local_repo_base_commit=LOCAL_REPO_BASE_COMMIT,
        lora_targets=targets,
        **extra,
    )
    (args.output_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return config


def save_local(model, tokenizer, optimizer, args, step, *, tag=None, data_cursor=0):
    """把本轮 adapter 与优化器状态写到 ``output_dir/<tag|stepNNNNNN>``。"""
    folder = args.output_dir / (tag or f"step{step:06d}")
    return save_checkpoint(
        model,
        tokenizer,
        optimizer,
        folder,
        outer_step=step,
        optimizer_updates=step,
        data_cursor_consumed=data_cursor,
    )
