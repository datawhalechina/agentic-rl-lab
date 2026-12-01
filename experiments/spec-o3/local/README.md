# 在本地 GPU 上运行 Spec-o3

模型读取光谱图，可调用工具重绘局部光谱，最后回答 YES 或 NO。先用监督微调（SFT）学习图文交互格式，再用 GRPO 训练模型。Torch 和 verl 各自完成两阶段，不混用 checkpoint。

## 1. 安装环境

先[安装本地运行环境](../../../local/README.md)。从仓库根目录执行本页命令。Torch 命令使用一张 CUDA GPU。verl SFT 和 RL 默认也各用一张 GPU，并使用 FSDP2。

## 2. 下载并整理数据

先准备 SFT 数据，再准备 RL 和评测数据。第二条命令读取 SFT 的光谱对象列表，从未在 SFT 出现的对象中抽取开发集。

```bash
uv run --project local python experiments/spec-o3/prepare_data.py sft &&
uv run --project local python experiments/spec-o3/prepare_data.py bench
```

脚本将数据写入 `experiments/spec-o3/datasets/`：

| 文件 | 用途 |
| --- | --- |
| `sft/sft_train.jsonl`、`sft/sft_val.jsonl` | SFT 训练 848 条、验证 94 条 |
| `rl/bench_rl_train.jsonl` | RL 训练 3,108 条 |
| `rl/bench_dev.jsonl` | 开发集评测 256 条 |
| `rl/bench_test.jsonl` | 完整测试集 6,754 条 |

JSONL 中的图片和光谱数组使用绝对路径。移动数据目录或换机器后，重新整理数据。

## 3. SFT 冷启动：2 个 epoch

两个阶段都在线记录。开始训练前登录一次 SwanLab，并设置基座和修订版。

```bash
MODEL=Qwen/Qwen3.5-4B
REVISION=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
uv run --project local swanlab login
```

### 3.1 用 PyTorch 训练

```bash
uv run --project local python experiments/spec-o3/local/train_sft_torch.py \
  --base-model "$MODEL" --model-revision "$REVISION" \
  --epochs 2 --batch-size 4 --rank 32 --learning-rate 2e-5 --seed 42 \
  --run-name spec-o3-sft --swanlab-mode online --output-dir outputs/spec-o3-sft
```

每轮结束时保存权重和训练状态。后续 Torch RL 和 SFT 评测都使用 `outputs/spec-o3-sft/epoch-2`。

### 3.2 用 verl 训练

```bash
NPROC_PER_NODE=1 uv run --project local bash experiments/spec-o3/local/run_sft_verl.sh \
  --base-model "$MODEL" --model-revision "$REVISION" \
  --epochs 2 --batch-size 4 --rank 32 --learning-rate 2e-5 --seed 42 \
  --run-name spec-o3-sft-verl --swanlab-mode online --output-dir outputs/spec-o3-sft-verl
```

verl RL 和 SFT 评测都使用 `outputs/spec-o3-sft-verl/epoch-2/adapter/`。

## 4. 从 SFT checkpoint 开始 GRPO：1 个 epoch

每批 8 道题，每题采样 8 条轨迹。完整训练集每轮 389 批，最后一批只有 4 道题。每 100 个累计 rollout step 和每轮结束时保存。每条轨迹最多 8 轮，包含最终回答。单轮最多生成 2,048 token，总上下文最多 16,384 token。

### 4.1 用 PyTorch 训练

```bash
uv run --project local python experiments/spec-o3/local/train_rl_torch.py \
  --state-path outputs/spec-o3-sft/epoch-2 --model-revision "$REVISION" \
  --epochs 1 --batch-size 8 --group-size 8 --learning-rate 1e-6 \
  --max-turns 8 --max-tokens 2048 --max-seq-len 16384 \
  --temperature 1.0 --top-p 1.0 --save-every 100 --seed 42 \
  --run-name spec-o3-rl --swanlab-mode online --output-dir outputs/spec-o3-rl
```

从 SFT 开始时，Torch 使用新的优化器。第 1 轮结束后评测 `outputs/spec-o3-rl/epoch-1`。如需从已有 RL checkpoint 继续，传入该目录作为 `--state-path`，加 `--resume-optimizer` 恢复优化器，并另设输出目录。数据仍从头读取，步数和轮次重新编号。

### 4.2 用 verl 训练

先转换一轮 RL 数据。脚本将批次写入 `experiments/spec-o3/local/data/train-e1.jsonl`，并补齐尾批。填充行不产生训练信号。保持转换后的批次顺序。默认 3,108 条数据、每批 8 题、1 个 epoch 对应 389 步。自定义数据时，在转换命令中加 `--data` 和实际 JSONL 路径，并按脚本实际打印的步数调整训练步数和评测 checkpoint。

```bash
uv run --project local python experiments/spec-o3/local/prepare_verl.py \
  --epochs 1 --batch-size 8 --seed 42 \
  --output experiments/spec-o3/local/data/train-e1.jsonl
```

以下命令沿用第 3 节的 `MODEL` 和 `REVISION`。

verl 默认只加载 SFT 适配器，并使用新的优化器。衔接 SFT 时保持 `trainer.resume_mode=disable`。

```bash
SWANLAB_MODE=online SWANLAB_LOG_DIR="$PWD/outputs/spec-o3-verl/swanlog" \
  uv run --project local bash experiments/spec-o3/local/train_ppo.sh \
  "actor_rollout_ref.model.path=$MODEL" "tutorial.model_revision=$REVISION" \
  actor_rollout_ref.model.lora_adapter_path=outputs/spec-o3-sft-verl/epoch-2/adapter \
  trainer.n_gpus_per_node=1 trainer.nnodes=1 trainer.resume_mode=disable \
  trainer.total_epochs=1 trainer.total_training_steps=389 \
  data.train_batch_size=8 "data.train_files=$PWD/experiments/spec-o3/local/data/train-e1.jsonl" \
  trainer.default_local_dir=outputs/spec-o3-verl trainer.experiment_name=spec-o3-verl-e1 \
  actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.seed=42 tutorial.rollout.max_turns=8 \
  tutorial.rollout.max_tokens=2048 tutorial.rollout.max_seq_len=16384 \
  actor_rollout_ref.actor.checkpoint.save_lora_only=false \
  trainer.save_freq=100 'trainer.logger=[console,swanlab]'
```

如需显式继承 SFT 优化器，在上面的命令中追加 `tutorial.initial_optimizer_state=outputs/spec-o3-sft-verl/epoch-2`。此时恢复 Adam 动量和计数，学习率等超参数仍使用当前 RL 配置。两阶段必须使用 FSDP2 和相同的 GPU 总数。

RL 命令保存完整模型分片，供评测脚本导出基座和适配器。磁盘须容纳每次保存的分片及评测时导出的模型。重跑时另设训练目录和 SwanLab 日志目录，避免复用旧导出。

第 1 轮结束后，评测 `outputs/spec-o3-verl/global_step_389/actor`。verl RL 用 vLLM 采样。四个训练入口都使用 SwanLab 的 `agentic-rl-lab-spec-o3` 项目，日志目录为各训练目录下的 `swanlog/`。

### 4.3 4B 长训练：3 个 epoch

仍从 SFT 第 2 轮 checkpoint 开始。Torch 将 RL 的 `--epochs` 改为 3，另设运行名和输出目录。评测该目录下的 `epoch-3`。verl 将转换的 `--epochs` 改为 3，转换输出和训练输入都改为 `experiments/spec-o3/local/data/train-e3.jsonl`。训练仍用 `trainer.total_epochs=1`，一次读完转换后的三轮数据。默认数据对应 1167 步，将 `trainer.total_training_steps` 改为 1167。将训练目录改为 `outputs/spec-o3-verl-e3`，同步修改 SwanLab 日志目录和 `trainer.experiment_name`。评测使用 `outputs/spec-o3-verl-e3/global_step_1167/actor`，并另设评测输出目录。

Torch 三轮训练使用 `--run-name spec-o3-rl-e3 --output-dir outputs/spec-o3-rl-e3`，下节按此路径评测。

训练 9B 时，先将 `MODEL` 设为 `Qwen/Qwen3.5-9B`，将 `REVISION` 设为所选 9B 版本（未固定时为 `main`）。按第 3 节重新训练独立的 9B SFT，Torch 和 verl 输出分别使用 `outputs/spec-o3-9b-sft`、`outputs/spec-o3-9b-sft-verl`，运行名相应加上 `9b`。然后按本节从各自的 9B SFT epoch-2 开始三轮 RL，输出分别使用 `outputs/spec-o3-9b-rl-e3`、`outputs/spec-o3-9b-verl-e3`。verl 的适配器路径改为 `outputs/spec-o3-9b-sft-verl/epoch-2/adapter`，总步数仍为 1167。同步修改各次运行的 SwanLab 日志目录和运行名。4B 的修订版与 checkpoint 不能用于 9B。

## 5. 评测基座、SFT 和 RL

各组都使用默认开发集的 256 道题。单轮生成上限统一为 6,144 token，总上下文上限为 16,384 token。并发为 16，温度为 0.6，随机种子为 42。基座评测不传 `--model-path`，脚本会追加最终答案格式提醒。

原章历史结果中，4B Base 的单轮上限为 6,132 token，4B SFT 为 2,048 token；本页统一预算重新评测的结果与其口径不同。

在评测所用终端设置基座和版本。若训练使用其他基座路径，换成训练时的路径。

```bash
MODEL=Qwen/Qwen3.5-4B
REVISION=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
```

```bash
uv run --project local python experiments/spec-o3/local/eval_torch.py \
  --base-model "$MODEL" --model-revision "$REVISION" \
  --max-tokens 6144 --max-seq-len 16384 --concurrency 16 --temperature 0.6 --seed 42 \
  --output outputs/spec-o3-eval-base
```

### 5.1 Torch checkpoint

```bash
uv run --project local python experiments/spec-o3/local/eval_torch.py \
  --base-model "$MODEL" --model-revision "$REVISION" \
  --model-path outputs/spec-o3-sft/epoch-2 \
  --max-tokens 6144 --max-seq-len 16384 --concurrency 16 --temperature 0.6 --seed 42 \
  --output outputs/spec-o3-eval-sft

uv run --project local python experiments/spec-o3/local/eval_torch.py \
  --base-model "$MODEL" --model-revision "$REVISION" \
  --model-path outputs/spec-o3-rl/epoch-1 \
  --max-tokens 6144 --max-seq-len 16384 --concurrency 16 --temperature 0.6 --seed 42 \
  --output outputs/spec-o3-eval-rl
```

### 5.2 verl checkpoint

下面的 RL 命令评测第 4.2 节默认训练得到的 `outputs/spec-o3-verl/global_step_389/actor`。自定义数据或三轮训练时，换成对应训练目录和步数的 checkpoint。

```bash
uv run --project local python experiments/spec-o3/local/eval_torch.py \
  --base-model "$MODEL" --model-revision "$REVISION" \
  --model-path outputs/spec-o3-sft-verl/epoch-2/adapter \
  --max-tokens 6144 --max-seq-len 16384 --concurrency 16 --temperature 0.6 --seed 42 \
  --output outputs/spec-o3-eval-sft-verl

uv run --project local bash experiments/spec-o3/local/eval_verl.sh \
  outputs/spec-o3-verl/global_step_389/actor \
  --base-model "$MODEL" --model-revision "$REVISION" \
  --max-tokens 6144 --max-seq-len 16384 --concurrency 16 --temperature 0.6 --seed 42 \
  --output outputs/spec-o3-eval-rl-verl
```

### 5.3 4B RL 第 3 轮

以下命令继续使用上面的 4B `MODEL` 和 `REVISION`。

```bash
uv run --project local python experiments/spec-o3/local/eval_torch.py \
  --base-model "$MODEL" --model-revision "$REVISION" \
  --model-path outputs/spec-o3-rl-e3/epoch-3 \
  --max-tokens 6144 --max-seq-len 16384 --concurrency 16 --temperature 0.6 --seed 42 \
  --output outputs/spec-o3-eval-4b-rl-e3

uv run --project local bash experiments/spec-o3/local/eval_verl.sh \
  outputs/spec-o3-verl-e3/global_step_1167/actor \
  --base-model "$MODEL" --model-revision "$REVISION" \
  --max-tokens 6144 --max-seq-len 16384 --concurrency 16 --temperature 0.6 --seed 42 \
  --output outputs/spec-o3-eval-4b-rl-e3-verl
```

### 5.4 9B RL 第 3 轮

先完成第 4.3 节的独立 9B 训练。

```bash
MODEL=Qwen/Qwen3.5-9B

uv run --project local python experiments/spec-o3/local/eval_torch.py \
  --base-model "$MODEL" \
  --model-path outputs/spec-o3-9b-rl-e3/epoch-3 \
  --max-tokens 6144 --max-seq-len 16384 --concurrency 16 --temperature 0.6 --seed 42 \
  --output outputs/spec-o3-eval-9b-rl-e3

uv run --project local bash experiments/spec-o3/local/eval_verl.sh \
  outputs/spec-o3-9b-verl-e3/global_step_1167/actor \
  --base-model "$MODEL" \
  --max-tokens 6144 --max-seq-len 16384 --concurrency 16 --temperature 0.6 --seed 42 \
  --output outputs/spec-o3-eval-9b-rl-e3-verl
```

每次评测使用独立的输出目录，保存 `metrics.json`、`trajectories.jsonl` 和工具生成的图片。

默认评测 `experiments/spec-o3/datasets/rl/bench_dev.jsonl`。评测完整测试集前，先查看 `experiments/spec-o3/datasets/rl/bench_stats.json` 的 `sft_test_source_overlap`。如有重叠，先从测试集排除在 SFT 中出现过的光谱对象，再用 `--data` 指定清理后的 JSONL。

## 6. 比较结果

使用各次评测保存的 `metrics.json`。原章的 `analysis.py` 绘制固定的历史结果，不读取本页生成的数据。

## 7. 查看参数

```bash
uv run --project local python experiments/spec-o3/prepare_data.py --help
uv run --project local python experiments/spec-o3/local/train_sft_torch.py --help
uv run --project local bash experiments/spec-o3/local/run_sft_verl.sh --help
uv run --project local python experiments/spec-o3/local/train_rl_torch.py --help
uv run --project local python experiments/spec-o3/local/prepare_verl.py --help
uv run --project local bash experiments/spec-o3/local/train_ppo.sh --help
uv run --project local python experiments/spec-o3/local/eval_torch.py --help
```
