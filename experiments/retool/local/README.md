# ReTool 快速启动

用 Qwen3.5-4B 学习调用 Python 工具，再在 AIME25 上评测。工具在本地子进程执行模型生成的代码，限制执行时间和返回长度，但不隔离文件访问。Math-Verify 判断答案是否数学等价。

先[安装本地运行环境](../../../local/README.md)。从仓库根目录执行本页命令。

## 1. 下载数据

```bash
uv run --project local python experiments/retool/prepare_data.py &&
uv run --project local python experiments/opsd/00-datasets.py --only aime25
```

训练读取由 DAPO-Math-17k 整理出的 `experiments/retool/datasets/train.jsonl`。50 条开发集不参与训练。评测读取 `experiments/opsd/datasets/aime_2025`。

## 2. 启动训练

任选 Torch 或 verl。下面先训练 20 步，每 5 步保存一次。每步 8 题，每题 8 条轨迹，LoRA rank 为 32。将 `MODEL` 设为同一份 Qwen3.5-4B 快照。两种后端都在线记录，训练前登录一次 SwanLab。

```bash
MODEL='<本地 Qwen3.5-4B 模型目录>'
uv run --project local swanlab login
```

### 2.1 用 PyTorch 训练

```bash
uv run --project local python experiments/retool/local/train_torch.py \
  --base-model "$MODEL" --max-steps 20 --save-every 5 \
  --questions-per-batch 8 --group-size 8 --lora-rank 32 \
  --learning-rate 4e-5 --beta1 0.9 --beta2 0.95 \
  --temperature 1.0 --top-p 1.0 --seed 42 --max-trajectory-tokens 8192 \
  --run-name retool-qwen35-4b-step20 --swanlab-mode online \
  --output-dir outputs/retool-torch-step20
```

评测用 `outputs/retool-torch-step20/step-20`。训练结束时也会保存 `final`。完整实验改为 `--max-steps 200 --save-every 50`，并把运行名和输出目录后缀改为 `step200`。这个入口不支持续训。重跑时使用新目录。

只检查 Torch 工具链时，可将每步题数改为 2，并用 `--swanlab-mode disabled` 跳过在线记录。另设输出目录。

### 2.2 用 verl 训练

```bash
uv run --project local python experiments/retool/local/prepare_verl.py \
  --max-steps 20 --questions-per-batch 8 --seed 42 \
  --output experiments/retool/local/data/train-step20.jsonl &&

SWANLAB_MODE=online SWANLAB_LOG_DIR="$PWD/outputs/retool-verl-step20/swanlog" \
  uv run --project local bash experiments/retool/local/train_ppo.sh \
  "actor_rollout_ref.model.path=$MODEL" actor_rollout_ref.model.lora_rank=32 \
  actor_rollout_ref.actor.optim.lr=4e-5 'actor_rollout_ref.actor.optim.betas=[0.9,0.95]' \
  actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.seed=42 \
  tutorial.rollout.max_trajectory_tokens=8192 \
  "data.train_files=$PWD/experiments/retool/local/data/train-step20.jsonl" \
  trainer.total_training_steps=20 data.train_batch_size=8 trainer.save_freq=5 \
  actor_rollout_ref.actor.checkpoint.save_lora_only=false \
  trainer.experiment_name=retool-qwen35-4b-verl-step20 \
  trainer.default_local_dir=outputs/retool-verl-step20 'trainer.logger=[console,swanlab]'
```

转换脚本将 20 个批次写入 `train-step20.jsonl`。verl 按文件顺序读题，在单卡上用 FSDP2 训练、用 vLLM 采样，默认不续训。评测用 `outputs/retool-verl-step20/global_step_20/actor`。完整实验把转换和训练都改为 200 步，将 `trainer.save_freq` 改为 50，并同步改转换文件名、`data.train_files`、运行名、输出目录和 SwanLab 日志目录。

训练命令保存完整模型分片，供评测脚本导出基座和适配器。磁盘须容纳每次保存的分片及评测时导出的模型。重跑时另设训练目录，避免复用旧导出。

Torch 将 SwanLab 日志写入训练目录下的 `swanlog/`。两种后端都在终端打印训练指标，参见[日志说明](../../../local/LOGGING.md)。

两种后端默认最多调用工具 4 次、最多生成 6 轮。正确答案记 `+1`，错误答案或非法格式记 `-1`。相对优势为该轨迹奖励减去同题组内均值。

## 3. 运行评测

用同一份基座快照评测全部 30 道 AIME25 题。每题采样 12 条轨迹，温度 1.0，top-p 0.7。先评测基座，再评测所选训练后端的 checkpoint。

### 3.1 基座

```bash
uv run --project local python experiments/retool/local/eval_torch.py \
  --base-model "$MODEL" --mode retool --val-n 12 --temperature 1.0 --top-p 0.7 \
  --output outputs/retool-eval/aime25-base.jsonl
```

### 3.2 Torch checkpoint

```bash
uv run --project local python experiments/retool/local/eval_torch.py \
  --base-model "$MODEL" --mode retool --val-n 12 --temperature 1.0 --top-p 0.7 \
  --model-path outputs/retool-torch-step20/step-20 \
  --output outputs/retool-eval/aime25-torch-step20.jsonl
```

### 3.3 verl checkpoint

```bash
uv run --project local bash experiments/retool/local/eval_verl.sh \
  outputs/retool-verl-step20/global_step_20/actor \
  --base-model "$MODEL" --mode retool --val-n 12 --temperature 1.0 --top-p 0.7 \
  --output outputs/retool-eval/aime25-verl-step20.jsonl
```

评测完整实验时，将训练目录后缀改为 `step200`，checkpoint 改为 `step-200` 或 `global_step_200/actor`，并另设输出文件。JSONL 逐题记录结果，末行是汇总。

如只检查评测流程，可加 `--limit` 指定题数。无工具对照用 `--mode text-only`，按规范化后的整数比较答案。每次评测另设 `--output`，保留已有结果。

## 4. 绘制本次结果

绘图读取评测 JSONL 的末行汇总，展示 Average@12、Pass@12 和格式率。

### 4.1 Torch

```bash
uv run --project local python experiments/retool/local/plot_results.py \
  --base outputs/retool-eval/aime25-base.jsonl \
  --checkpoint outputs/retool-eval/aime25-torch-step20.jsonl \
  --output outputs/retool-eval/torch-step20.png
```

### 4.2 verl

```bash
uv run --project local python experiments/retool/local/plot_results.py \
  --base outputs/retool-eval/aime25-base.jsonl \
  --checkpoint outputs/retool-eval/aime25-verl-step20.jsonl \
  --output outputs/retool-eval/verl-step20.png
```
