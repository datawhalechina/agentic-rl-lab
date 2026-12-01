# 原生 verl TrainingWorker 的建立、Datum 打包与 checkpoint 辅助函数。
#
# 章节仍决定采样、奖励、优势、更新次数和保存时机。训练由 verl 的
# FSDP2 engine 完成；这里不接管章节循环，也不模拟远程训练客户端。

import copy
import hashlib
import json
import os
import re
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from time import perf_counter
from types import MethodType

import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download
from peft import get_peft_model_state_dict
from safetensors.torch import save_file
from verl.models.transformers.qwen2_vl import get_rope_index
from verl.trainer.config import CheckpointConfig
from verl.utils import tensordict_utils as tu
from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
from verl.workers.config.engine import TrainingWorkerConfig
from verl.workers.engine_workers import TrainingWorker

from local.multimodal import model_input_to_hf
from local.torch_runtime import _restore_adapter_settings

DEFAULT_LORA_TARGETS = (
    "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,"
    "in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj"
)

_HF_SAMPLING_FORWARDS = {}


def _value(value):
    """PyTRIO TensorData 和 NumPy/Torch 数组都转换为普通序列。"""
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "data"):
        return value.data
    return value


def _model_input_to_hf(model_input, tokenizer, processor, device):
    """把 ModelInput 展成 Transformers 输入；文本本地拼接，图像走共享层。

    文本 chunk 直接拼接 token，不重新套聊天模板，保持 Datum 的 target
    位置不变。图像 chunk 交给共享层的 ``local.multimodal.model_input_to_hf``，
    需章节传入对应的图像处理器。
    """
    chunks = getattr(model_input, "chunks", None)
    if chunks is None:
        tokens = list(model_input)
        inputs = torch.tensor([tokens], dtype=torch.long, device=device)
        return {"input_ids": inputs, "attention_mask": torch.ones_like(inputs)}
    if not all(hasattr(chunk, "tokens") for chunk in chunks):
        return model_input_to_hf(model_input, tokenizer, processor, device)
    tokens = [int(value) for chunk in chunks for value in chunk.tokens]
    if not tokens:
        raise ValueError("模型输入为空")
    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
    return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}


def build_worker(args, *, loss_fn=None):
    """为当前 torchrun rank 建立原生 FSDP2 训练 worker，并绑定损失函数。"""
    if "LOCAL_RANK" not in os.environ:
        raise RuntimeError(
            "verl 入口请使用 torchrun --standalone --nproc_per_node=N 启动"
        )
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.device = f"cuda:{local_rank}"
    revision_field = "model_revision" if hasattr(args, "model_revision") else "revision"
    _restore_adapter_settings(
        args, getattr(args, "adapter_path", None), revision_field=revision_field
    )
    targets = getattr(args, "lora_target_modules", None) or getattr(
        args, "target_modules", None
    )
    targets = targets or DEFAULT_LORA_TARGETS
    if isinstance(targets, str):
        targets = [name.strip() for name in targets.split(",") if name.strip()]
    if not getattr(args, "train_unembed", True):
        targets = [name for name in targets if name != "lm_head"]
    model_path = args.base_model
    revision = getattr(args, "model_revision", None) or getattr(args, "revision", None)
    if revision is not None and not Path(model_path).exists():
        model_path = snapshot_download(repo_id=model_path, revision=revision)
        # Hub 返回的缓存目录已经解析 main/tag；同时保留其实际 commit，
        # 供没有传递 config._commit_hash 的模型包装器和后续阶段复用。
        snapshot = Path(model_path)
        if snapshot.parent.name == "snapshots" and re.fullmatch(
            r"[0-9a-fA-F]{40}", snapshot.name
        ):
            revision = snapshot.name
    model = HFModelConfig(
        path=model_path,
        lora_rank=args.lora_rank,
        lora_alpha=getattr(args, "lora_alpha", None) or args.lora_rank,
        target_modules=targets,
        exclude_modules=r".*(?:visual|vision_tower|vision_model).*",
        enable_gradient_checkpointing=getattr(args, "gradient_checkpointing", True),
        use_remove_padding=False,
        use_fused_kernels=False,
        override_config={"attn_implementation": "sdpa"},
        lora_adapter_path=(
            str(args.adapter_path) if getattr(args, "adapter_path", None) else None
        ),
    )
    dtype = getattr(args, "dtype", "bfloat16")
    if dtype not in {"bfloat16", "float32"}:
        raise ValueError("dtype 需要 bfloat16 或 float32")
    precision = "bf16" if dtype == "bfloat16" else "fp32"
    engine = FSDPEngineConfig(
        strategy="fsdp2",
        model_dtype=precision,
        dtype=dtype,
        mixed_precision={
            "param_dtype": precision,
            "reduce_dtype": "fp32",
            "buffer_dtype": "fp32",
        },
        use_dynamic_bsz=False,
        micro_batch_size_per_gpu=getattr(args, "microbatch_size", 1),
        infer_micro_batch_size_per_gpu=1,
        use_remove_padding=False,
        use_fused_kernels=False,
        use_torch_compile=False,
        ulysses_sequence_parallel_size=1,
        seed=args.seed,
        optimizer_offload=getattr(args, "optimizer_offload", False),
    )
    clip_grad = getattr(args, "grad_clip_norm", float("inf"))
    if clip_grad < 0:
        raise ValueError("grad_clip_norm 不能为负数")
    optim = FSDPOptimizerConfig(
        lr=args.learning_rate,
        betas=(getattr(args, "beta1", 0.9), getattr(args, "beta2", 0.95)),
        weight_decay=getattr(args, "weight_decay", 0.0),
        clip_grad=clip_grad or float("inf"),  # PyTRIO 的 0 表示关闭裁剪。
        lr_scheduler_type="constant",
        override_optimizer_config={"eps": getattr(args, "adam_eps", 1e-12)},
    )
    worker = TrainingWorker(
        TrainingWorkerConfig(
            model_type="language_model",
            model_config=model,
            engine_config=engine,
            optimizer_config=optim,
            checkpoint_config=CheckpointConfig(save_lora_only=True),
        )
    )
    if hasattr(args, "output_dir"):
        paths = [str(args.output_dir)]
        dist.broadcast_object_list(paths, src=0)
        args.output_dir = Path(paths[0])
    # verl 的 Qwen3.5 训练补丁改写了 cache 和多模态前向；采样使用 HF 原生路径。
    worker.tutorial_hf_sampling_forwards = _capture_hf_sampling_forwards(
        model.hf_config.model_type
    )
    worker.reset()
    # adapter 元数据里记录的是 Hub 名字；定位器是该名字在本机的实际目录。
    worker.tutorial_base_model = args.base_model
    worker.tutorial_base_model_locator = str(Path(model_path).resolve())
    worker.tutorial_model_revision = (
        getattr(getattr(worker.engine.module, "config", None), "_commit_hash", None)
        or revision
    )
    # 章内还会按 args 建立图像 processor，须使用同一份基座版本。
    for name in ("model_revision", "revision"):
        if hasattr(args, name):
            setattr(args, name, worker.tutorial_model_revision)
    _use_explicit_targets(worker.engine)
    worker.set_loss_fn(loss_fn or datum_loss)
    for module in worker.engine.module.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    optimizer_step = worker.engine.optimizer_step

    def timed_optimizer_step(self):
        """执行原优化器步骤，并记录耗时。"""
        started = perf_counter()
        result = optimizer_step()
        self.tutorial_optimizer_seconds = perf_counter() - started
        return result

    worker.engine.optimizer_step = MethodType(timed_optimizer_step, worker.engine)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    return worker


def _use_explicit_targets(engine):
    """监督标签与模型输入分开，JEV 的 A/B 标签不会替换输入中的 marker。"""
    original = engine.prepare_model_inputs

    def prepare(self, micro_batch):
        """准备模型输入，并用显式标签和多模态类型覆盖对应字段。"""
        inputs, output_args = original(micro_batch)
        if "mm_token_type_ids" in micro_batch:
            inputs["mm_token_type_ids"] = torch.nested.to_padded_tensor(
                micro_batch["mm_token_type_ids"],
                padding=0,
                output_size=tuple(inputs["input_ids"].shape),
            )
        if "target_tokens" in micro_batch:
            # 稠密前向、无序列并行；标签无需再次切片。
            output_args["input_ids_rmpad_rolled"] = micro_batch[
                "target_tokens"
            ].values()
        return inputs, output_args

    engine.prepare_model_inputs = MethodType(prepare, engine)


def _capture_hf_sampling_forwards(model_type):
    """在 verl 初始化训练模型前保留 Qwen3.5 的 HF 生成实现。"""
    if model_type not in {"qwen3_5", "qwen3_5_moe"}:
        return {}
    if _HF_SAMPLING_FORWARDS:
        return dict(_HF_SAMPLING_FORWARDS)
    methods = {}
    # verl 同时修改稠密与 MoE 类；教师也会使用这些全局类。
    for family, prefix in (("qwen3_5", "Qwen3_5"), ("qwen3_5_moe", "Qwen3_5Moe")):
        module = import_module(f"transformers.models.{family}.modeling_{family}")
        for suffix in (
            "Model",
            "ForConditionalGeneration",
            "DecoderLayer",
            "GatedDeltaNet",
        ):
            cls = getattr(module, prefix + suffix)
            methods[cls] = cls.forward
    _HF_SAMPLING_FORWARDS.update(methods)
    return methods


@contextmanager
def _hf_sampling_forwards(worker):
    """生成与教师打分沿用 HF cache/mRoPE；退出后恢复 verl 训练前向。"""
    original = getattr(worker, "tutorial_hf_sampling_forwards", {})
    training = {cls: cls.forward for cls in original}
    try:
        for cls, forward in original.items():
            cls.forward = forward
        yield
    finally:
        for cls, forward in training.items():
            cls.forward = forward


@contextmanager
def sampling_context(worker, *, seed):
    """所有 rank 采样同一策略快照；显式聚合 HF generate 访问的根参数。

    解码器层继续使用原生 FSDP2 钩子。生成和教师打分结束后，
    根参数重新分片，随后才进入 train_batch。无需复制第二个学生模型。
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with worker.engine.eval_mode(), _hf_sampling_forwards(worker):
        module = worker.engine.module
        # 固定 Torch 2.11 的 unshard() 只初始化参数组，不建立根/子 FSDP 状态。
        # PEFT.generate 和分块 logprob 的主干网络前向会绕过根 __call__；
        # 须先初始化整棵 FSDP 树，否则首个 decoder 会被误认作根，下一次
        # train_batch 将报「必须先通过根模块执行前向」。
        # 该版本没有单独的公开根初始化 API；此调用幂等，不执行额外模型前向。
        module._get_fsdp_state()._lazy_init()
        module.unshard()
        try:
            yield module
        finally:
            module.reshard()


def _nested(rows):
    """将非空、同秩的序列张量列表打包为 jagged tensor。

    一维输入各为 [L_i]，返回布局为 [batch, jagged_length]，values 为 [sum(L_i)]。
    二维输入各为 [D, L_i]，D 须一致，返回布局为 [batch, D, jagged_length]。
    二维 values 沿最后一维拼接为 [D, sum(L_i)]，使用 jagged_dim=2。
    两种布局的 offsets 都是长度为 batch + 1 的累计 token 偏移量：
    [0, L_0, L_0 + L_1, ...]，边界按输入顺序划分最后一维。
    """
    offsets = torch.tensor(
        [0, *[row.shape[-1] for row in rows]], dtype=torch.long
    ).cumsum(0)
    if rows[0].ndim == 1:
        return torch.nested.nested_tensor_from_jagged(torch.cat(rows), offsets)
    return torch.nested.nested_tensor_from_jagged(
        torch.cat(rows, dim=-1), offsets, jagged_dim=2
    )


def datum_batch(
    datums,
    worker,
    *,
    loss_kind="importance_sampling",
    reduction="sum",
    clip_low=0.8,
    clip_high=1.2,
    normalizer=None,
    completion_lengths=None,
):
    """打包 Datum，按 rank 分配；补齐行的 loss_mask 恒为零。

    normalizer 是整次参数更新的分母，物理 microbatch 不改变它。
    可传裸 Datum，也可传带 .datum 的章节 TrainingDatum。
    单轮蒸馏可传入逐条回答长度，避免用 logprob 是否为零推断有效位置。
    """
    if reduction not in {"sum", "token_mean"}:
        raise ValueError("reduction 需要 sum 或 token_mean")
    if not datums:
        raise ValueError("空训练组应由章节跳过参数更新")
    if completion_lengths is not None and len(completion_lengths) != len(datums):
        raise ValueError("completion_lengths 必须与 datums 逐条对应")
    tokenizer = worker.model_config.tokenizer
    processor = worker.model_config.processor
    records = []
    for index, item in enumerate(datums):
        datum = getattr(item, "datum", item)
        fields = {key: _value(value) for key, value in datum.loss_fn_inputs.items()}
        encoded = _model_input_to_hf(datum.model_input, tokenizer, processor, "cpu")
        tokens = encoded.pop("input_ids")[0]
        encoded.pop("attention_mask")
        token_types = encoded.pop("mm_token_type_ids", None)
        targets = torch.as_tensor(fields["target_tokens"], dtype=torch.long)
        if tokens.shape != targets.shape:
            raise ValueError(f"input/target 长度不同：{len(tokens)} / {len(targets)}")
        if loss_kind in {"cross_entropy", "ce"}:
            weights = torch.as_tensor(
                fields.get("weights", [1.0] * len(tokens)), dtype=torch.float32
            )
            mask = weights.ne(0).float()
        else:
            weights = torch.ones(len(tokens), dtype=torch.float32)
            old = torch.as_tensor(fields["logprobs"], dtype=torch.float32)
            adv = torch.as_tensor(fields["advantages"], dtype=torch.float32)
            explicit_mask = next(
                (
                    fields[key]
                    for key in ("loss_mask", "completion_mask", "action_mask")
                    if key in fields
                ),
                None,
            )
            if explicit_mask is None and completion_lengths is not None:
                length = int(completion_lengths[index])
                if not 0 <= length <= len(tokens):
                    raise ValueError("completion 长度超出 Datum 输入范围")
                explicit_mask = [0.0] * (len(tokens) - length) + [1.0] * length
            mask = (
                torch.as_tensor(explicit_mask, dtype=torch.float32)
                if explicit_mask is not None
                else ((old != 0) | (adv != 0)).float()
            )
        records.append(
            dict(
                tokens=tokens,
                targets=targets,
                fields=fields,
                visual=encoded,
                token_types=(
                    token_types[0]
                    if token_types is not None
                    else torch.zeros_like(tokens)
                ),
                weights=weights,
                mask=mask,
            )
        )

    # 每个 rank 的 rollout 应相同，只有训练数据被分片；提前发现随机状态偏移。
    signature = hashlib.sha256()
    for row in records:
        signature.update(row["tokens"].numpy().tobytes())
        signature.update(row["targets"].numpy().tobytes())
        signature.update(json.dumps(row["fields"], sort_keys=True).encode())
    initialized = dist.is_available() and dist.is_initialized()
    rank, world = (dist.get_rank(), dist.get_world_size()) if initialized else (0, 1)
    if world > 1:
        signatures = [None] * world
        dist.all_gather_object(signatures, signature.hexdigest())
        if len(set(signatures)) != 1:
            raise RuntimeError(
                "各 rank 的 rollout 不一致；请检查相同 seed、数据顺序和环境结果"
            )

    active_tokens = sum(float(row["mask"].sum()) for row in records)
    denominator = (
        float(normalizer)
        if normalizer is not None
        else (active_tokens if reduction == "token_mean" else 1.0)
    )
    if denominator <= 0:
        raise ValueError("训练分母必须大于零")
    real_size = len(records)
    # 固定大小的原生 microbatch 还要求每个 rank 的行数整除 microbatch。
    # 零权重填充只满足执行形状，不能进入逻辑批的分母或 token 统计。
    engine = getattr(worker, "engine_config", None)
    microbatch = int(getattr(engine, "micro_batch_size_per_gpu", 1) or 1)
    if microbatch < 1:
        raise ValueError("micro_batch_size_per_gpu 必须为正")
    physical_batch = world * microbatch
    while len(records) % physical_batch:
        padding = dict(records[-1])
        padding["mask"] = torch.zeros_like(padding["mask"])
        padding["weights"] = torch.zeros_like(padding["weights"])
        padding["fields"] = {
            key: (
                [0.0] * len(value)
                if key
                in {
                    "advantages",
                    "weights",
                    "loss_mask",
                    "completion_mask",
                    "action_mask",
                    "sequence_scale",
                }
                else value
            )
            for key, value in padding["fields"].items()
        }
        records.append(padding)
    local_rows = records[rank::world]
    has_images = any(row["visual"] for row in records)
    positions = []
    for row in local_rows:
        text_positions = torch.arange(len(row["tokens"]), dtype=torch.long)
        if has_images:
            grids = {
                key: value
                for key, value in row["visual"].items()
                if key in {"image_grid_thw", "video_grid_thw", "second_per_grid_ts"}
            }
            vision = (
                get_rope_index(processor, row["tokens"], **grids)
                if grids
                else text_positions[None].expand(3, -1)
            )
            positions.append(torch.cat((text_positions[None], vision), dim=0))
        else:
            positions.append(text_positions)

    tensor_dict = {
        "input_ids": _nested([row["tokens"] for row in local_rows]),
        "target_tokens": _nested([row["targets"] for row in local_rows]),
        "position_ids": _nested(positions),
        "loss_mask": _nested([row["mask"] for row in local_rows]),
        "weights": _nested([row["weights"] for row in local_rows]),
    }
    for key in set().union(*(row["fields"] for row in local_rows)) - {
        "target_tokens",
        "weights",
        "loss_mask",
    }:
        tensor_dict[key] = _nested(
            [
                torch.as_tensor(
                    row["fields"].get(key, [0.0] * len(row["tokens"])),
                    dtype=torch.float32,
                )
                for row in local_rows
            ]
        )
    if has_images:
        tensor_dict["multi_modal_inputs"] = [row["visual"] for row in local_rows]
        tensor_dict["mm_token_type_ids"] = _nested(
            [row["token_types"] for row in local_rows]
        )
    return tu.get_tensordict(
        tensor_dict=tensor_dict,
        non_tensor_dict={
            "temperature": 1.0,
            "loss_kind": loss_kind,
            "loss_normalizer": denominator,
            "clip_low": clip_low,
            "clip_high": clip_high,
            "pad_token_id": (
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            ),
            "global_token_num": [len(row["tokens"]) for row in records[:real_size]],
            "update_lr_scheduler": False,
            "use_remove_padding": False,
            "use_fused_kernels": False,
            "calculate_entropy": False,
        },
    )


def datum_loss(model_output, data, dp_group=None):
    """显式 token 目标；FSDP 平均梯度前乘 DP 数，保持整轮分母。"""
    current = model_output["log_probs"].values()
    mask = data["loss_mask"].values().to(current)
    kind = tu.get(data, "loss_kind")
    if kind in {"cross_entropy", "ce"}:
        per_token = -current * data["weights"].values().to(current)
    else:
        old = data["logprobs"].values().to(current)
        advantages = data["advantages"].values().to(current)
        ratio = (current - old).exp()
        objective = ratio * advantages
        if kind == "ppo":
            clipped = (
                ratio.clamp(tu.get(data, "clip_low"), tu.get(data, "clip_high"))
                * advantages
            )
            objective = objective.minimum(clipped)
        elif kind != "importance_sampling":
            raise ValueError(f"未知损失 {kind}")
        per_token = -objective
    numerator = (per_token * mask).sum()
    denominator = float(tu.get(data, "loss_normalizer"))
    loss = numerator * int(tu.get(data, "dp_size", 1)) / denominator
    return loss, {
        "objective_sum": float(numerator.detach()),
        "loss_tokens": float(mask.sum()),
    }


def worker_metrics(result):
    """按原字段名返回数值指标。目标值分子和损失 token 数求和，其余取平均。"""
    def numbers(value):
        """递归提取数值、序列和标量对象中的浮点数。"""
        if isinstance(value, (int, float)):
            return [float(value)]
        if isinstance(value, (list, tuple)):
            return [number for item in value for number in numbers(item)]
        if hasattr(value, "item"):
            return [float(value.item())]
        return []

    return {
        key: (
            sum(values)
            if key in {"objective_sum", "loss_tokens"}
            else sum(values) / len(values)
        )
        for key, value in tu.get(result, "metrics").items()
        if (values := numbers(value))
    }


def save_worker_checkpoint(worker, folder, *, step):
    """所有 rank 一同写原生 verl checkpoint，rank 0 额外导出可移植 adapter。"""
    folder = Path(folder)
    module = worker.engine.module
    adapter_state = get_peft_model_state_dict(module)
    worker.save_checkpoint(str(folder), global_step=step)
    # 原生分片 checkpoint 保留优化器与 RNG；这里另导出可直接交给 PEFT 的 adapter。
    # PEFT 的默认 auto 在 lm_head 被 LoRA 命中时也保存该层冻结的基座权重，
    # 因此导出阶段的聚合内存和文件大小不止 LoRA 参数本身。
    full_adapter = {}
    for key in sorted(adapter_state):
        value = adapter_state[key]
        value = value.full_tensor() if hasattr(value, "full_tensor") else value
        if dist.get_rank() == 0:
            full_adapter[key] = value.detach().cpu().contiguous()
    if dist.get_rank() == 0:
        worker.model_config.tokenizer.save_pretrained(folder / "huggingface")
        adapter_dir = folder / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        save_file(full_adapter, str(adapter_dir / "adapter_model.safetensors"))
        adapter_config = copy.copy(module.peft_config["default"])
        adapter_config.base_model_name_or_path = worker.tutorial_base_model
        adapter_config.revision = worker.tutorial_model_revision
        adapter_config.save_pretrained(adapter_dir)
        worker.model_config.tokenizer.save_pretrained(adapter_dir)
        (adapter_dir / "training_metadata.json").write_text(
            json.dumps(
                {
                    "base_model": worker.tutorial_base_model,
                    "offline_locator": worker.tutorial_base_model_locator,
                    "revision": worker.tutorial_model_revision,
                    "lora_rank": worker.model_config.lora_rank,
                    "lora_alpha": worker.model_config.lora_alpha,
                    "target_modules": worker.model_config.target_modules,
                    "global_step": step,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    dist.barrier()
    return {"state": str(folder), "sampler_weights": str(folder / "adapter")}
