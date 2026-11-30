# 本地运行环境

`local/` 提供各章共用的 CUDA 依赖和训练运行模块。各章本地教程见[首页目录](../README.md#文章目录)的「本地运行」一列。

## 目录里有什么

| 文件 | 作用 |
| --- | --- |
| `torch_runtime.py` | 运行时主体：参数校验、模型加载、LoRA 挂载、逐 token logprob、checkpoint 保存与重载 |
| `sampling.py` | Torch 后端的采样器：`TorchSampler`、生成分批和评测采样 |
| `generation_batch.py` | 解析生成批次上限，根据章节、设备和就绪请求数确定实际配置 |
| `types.py` | 章节共用的 `Example` / `Sample` 记录 |
| `verl_worker.py` | 原生 `TrainingWorker` 的建立、Datum 打包、采样上下文与 checkpoint 导出 |
| `verl_runtime.py` | 组优势、损失上下文与 reward hook |
| `verl_trainer.py` | `tutorial_sync` 注册与章节覆盖，驱动进程退出时关闭 vLLM 引擎 |
| `verl_logging.py` | 原生张量转成章节监控量 |
| `single_turn_agent.py` | GRPO / GSPO 的单轮 agent loop，注册到原生 AgentLoop |
| `tool_verl.py` | 工具章的 agent loop、组级裁判、工具损失与 trainer 注册 |
| `tool_training.py` | 工具章的模型加载、Datum 前向与运行记录 |
| `distillation_ops.py` | OPD / JEV 的 teacher 加载与逐 token 目标 |
| `eval_runtime.py` | 加载章的原 eval 脚本并跑 AIME 评测 |
| `multimodal.py` | `ModelInput` 转 Transformers 输入，展开 `image_pad` |
| `batched_generation.py` | Qwen3.5 批量采样：合并文本请求，或为单个图文请求生成多个回答 |
| `upstream.py` | 按路径加载各章原脚本并复用它的 parser，不改原文件 |
| `tracking.py` | SwanLab 记录，指标同时打印到 stdout |
| `verl_base.yaml` | 原生 verl 公共 Hydra 配置：FSDP2，`target_modules` 不含 `lm_head` |
| `vllm_compat.py` | 校验输出层 LoRA 不使用 merge，必须走独立 adapter 同步 |
| `verl_export.py` | 给 merger 导出的 adapter 补回基座身份 |
| `LOGGING.md` | 常用日志键、判读方法与保存产物 |
| `pyproject.toml` | 各章共用的 CUDA 依赖与软件源 |
| `uv.lock` | uv 解析并锁定的依赖版本 |
| `.python-version` | 本地项目的 Python 版本 |

## 安装

环境要求 Linux x86_64、CUDA 13.0 驱动和 `uv`。

ALFWorld 的部分传递依赖需要源码构建，请安装 C/C++ 编译器、make 和 CMake。

从仓库根目录执行：

```bash
uv sync --project local --locked
```

`local/` 是独立的 uv 项目，使用 Python 3.12.13。各章从仓库根目录用 `uv run --project local` 选择该环境。

项目包含 PyTorch 和 verl 两个后端，以及各章的数据处理、评测与 ALFWorld 依赖。安装的 `pytrio` 包用于复用章节的数据接口。运行这些示例无需登录 PyTRIO 云服务。

可选包 `causal-conv1d==1.7.0` 在 PyPI 上只有源码分发，编译需要 `CUDA_HOME` 指向 CUDA 13.0 工具链。不装也能跑，Qwen3.5 的线性注意力退回 PyTorch 实现。

### ALFWorld 环境依赖

共用项目包含 `alfworld==0.4.2` 和 `spacy==3.8.13`。ALFWorld、TEMPO 和 AgentOPSD 使用同一个环境。

## 导入自检

```bash
uv run --project local python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); assert torch.version.cuda == "13.0"; print(torch.cuda.get_device_name(0))'
uv run --project local python -c 'from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen; print("is_fast_path_available:", qwen.is_fast_path_available); print("chunk_gated_delta_rule:", getattr(qwen.chunk_gated_delta_rule, "__module__", "缺失")); print("causal_conv1d_fn:", getattr(qwen.causal_conv1d_fn, "__module__", "缺失"))'
```

## 运行

首次运行可从 [GRPO](../experiments/grpo/local/README.md) 开始。

用 `train_ppo.sh` 启动时，vLLM 的默认预算为整张 GPU 显存的 50%。与其他进程共用 GPU 时，可在该命令末尾添加 `actor_rollout_ref.rollout.gpu_memory_utilization=0.4`，将预算设为 40%。

GRPO 的 PyTorch 入口用 `train/optimizer_updates` 记录更新次数。GRPO 的 verl 主配置用 `tutorial/skipped_zero_signal` 标记因优势全为零而跳过更新的轮次。指标含义见[训练日志](LOGGING.md)。

## 载入 Torch 训练结果

GRPO 的 Torch 训练把最终 LoRA 适配器写进输出目录的 `final/`。在代码中填入基座模型目录和训练输出目录，从仓库根目录运行：

```python
from pathlib import Path

import torch
from peft import PeftModel

from local.torch_runtime import load_base_model

base, tokenizer = load_base_model("<本地 Qwen3.5-4B 模型目录>", None, "cuda:0", "bfloat16")
output_dir = Path("outputs/grpo-torch")
model = PeftModel.from_pretrained(base, output_dir / "final").eval()

ids = tokenizer("How many r's are in strawberry?", return_tensors="pt").input_ids.to(model.device)
with torch.no_grad():
    logits = model(input_ids=ids).logits
next_token = int(logits[0, -1].argmax())
print(logits.shape, next_token, repr(tokenizer.decode([next_token])))
```

这段代码执行一次文本前向，打印 logits 形状、分数最高的下一个 token 的 ID 和解码结果。

运行失败时先执行上面的导入自检。重新安装锁定的依赖使用 `uv sync --project local --locked`。修改依赖后，由维护者运行 `uv lock --project local` 更新锁文件并验证安装。
