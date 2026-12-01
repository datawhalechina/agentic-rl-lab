# 用 Qwen3.5-4B 训练 DAPO

在 DAPO-Math 上训练 [DAPO](../readme.md)，再用 AIME25 评测基座模型和 LoRA 适配器。

按[本地 CUDA 项目](../../../local/README.md)安装依赖，从仓库根目录执行以下命令。示例使用模型标识 `Qwen/Qwen3.5-4B`，也可将 `--base-model` 的值替换为本地 Qwen3.5-4B 快照目录。

## 1. 下载数据

```bash
uv run --project local python experiments/dapo/prepare_data.py
```

脚本将 DAPO-Math 去重，并剔除答案冲突的题。训练集写入 `experiments/dapo/datasets/train.jsonl`，另留 50 题到 `dev.jsonl`。AIME25 保存到同目录下的 `aime_2025/`。下面两个训练入口直接读取 `train.jsonl`，不使用 `dev.jsonl`。

## 2. 启动训练

先登录一次 SwanLab，再选一个后端在线记录指标。

```bash
uv run --project local swanlab login
```

### 2.1 用 PyTorch 训练

```bash
uv run --project local python -m experiments.dapo.local.train_torch \
  --base-model Qwen/Qwen3.5-4B --algorithm dapo --max-steps 10 \
  --groups-per-step 4 --group-size 8 --max-candidate-multiplier 2 \
  --max-prompt-tokens 512 --max-tokens 4096 --overlong-cache 1024 \
  --swanlab-mode online --output-dir outputs/dapo-torch-step10
```

正常结束时，脚本在 `outputs/dapo-torch-step10/final/` 中保存 LoRA 适配器、tokenizer 和 `training_state.pt`。

### 2.2 用 verl 训练

下面用单卡。本章代码负责采样、判分和补采，verl 的 FSDP2 worker 负责参数更新。

```bash
NPROC_PER_NODE=1 uv run --project local bash experiments/dapo/local/run_verl.sh \
  --base-model Qwen/Qwen3.5-4B --algorithm dapo --max-steps 10 \
  --groups-per-step 4 --group-size 8 --max-candidate-multiplier 2 \
  --max-prompt-tokens 512 --max-tokens 4096 --overlong-cache 1024 \
  --swanlab-mode online --output-dir outputs/dapo-verl-step10
```

正常结束时，脚本将 checkpoint 写到 `outputs/dapo-verl-step10/final/actor/`，并在其中导出 `adapter/`。

### 2.3 补采与保存

每步收集 4 个有效题组，每题采样 8 条回答，最多尝试 8 个候选组。有效组同时有答对和答错的回答，并满足完整性检查。候选用完后，训练使用已收集的有效组。如果没有有效组，本步跳过更新，可查看 `train/update_skipped`。回答进入生成上限前最后 1024 token 的区间后，按长度扣分。

周期保存目录分别为 `step-N/` 和 `global_step_<N>/actor/`。重复运行时，用 `--output-dir` 指定一个尚不存在的目录。

如需对照，在同一后端改用 `--algorithm grpo` 并另设输出目录：该模式仍筛选有效组，但不补采、不扣超长分，按回答归约损失，裁剪上界从 1.28 改为 1.2。

## 3. 运行 AIME25 评测

逐题结果和汇总写入 JSONL。

若训练时改了 `--output-dir`，也要把下面的 `--model-path` 改成新目录下的适配器，并为这次评测另设 `--output`。

### 3.1 评测基座模型

```bash
uv run --project local python -m experiments.dapo.local.eval_torch \
  --base-model Qwen/Qwen3.5-4B
```

### 3.2 评测 PyTorch 训练结果

```bash
uv run --project local python -m experiments.dapo.local.eval_torch \
  --model-path outputs/dapo-torch-step10/final \
  --output eval-results/aime25-dapo-torch-step10.jsonl
```

### 3.3 评测 verl 训练结果

```bash
uv run --project local python -m experiments.dapo.local.eval_torch \
  --model-path outputs/dapo-verl-step10/final/actor/adapter \
  --output eval-results/aime25-dapo-verl-step10.jsonl
```
