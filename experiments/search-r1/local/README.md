# Search-R1 快速启动

用 Qwen3.5-4B 学习调用搜索工具，再在开发集上评测。训练按最终答案与格式打分，并减去同题组内奖励均值。

先[安装本地运行环境](../../../local/README.md)。从仓库根目录执行本页命令。

## 1. 下载数据

```bash
uv run --project local python experiments/search-r1/prepare_data.py
```

脚本在 `experiments/search-r1/datasets/` 写入 `train.jsonl`、`dev.jsonl` 和 `test.jsonl`。评测读取固定的 `dev.jsonl`，7 个来源各取 10 题，共 70 题。

默认使用 DeepSeek 官方 Search API。在 `experiments/search-r1/.env` 或环境变量中设置 `DEEPSEEK_API_KEY`，也兼容 `DEEPSEEK_KEY`。每次请求最多取 3 条结果，优先使用 `snippet`，缺失时使用 `summary`。英文 Wikipedia 后端不需要密钥，但运行机器必须能访问 `en.wikipedia.org`。Wikipedia 固定请求前 3 条，不受 `--search-count` 控制。DeepSeek 默认并发 16、超时 60 秒，Wikipedia 默认并发 3、超时 15 秒。

## 2. 启动训练

任选 Torch 或 verl。下面先训练 20 步，每 5 步保存一次。每步 8 题，每题 8 条轨迹，单条轨迹最多 8192 token。示例使用入口支持的模型 ID，首次加载需要下载权重。已有本地快照时，可将 `MODEL` 改为机器上真实存在的目录。两种后端都在线记录，训练前登录一次 SwanLab。

```bash
MODEL=Qwen/Qwen3.5-4B
SEARCH_BACKEND=deepseek
uv run --project local swanlab login
```

如需运行 Wikipedia 版本，在训练前设置 `SEARCH_BACKEND=wikipedia`。训练目录和运行名随该变量区分。用 `search/error_rate` 区分搜索失败与正常返回空结果。

### 2.1 用 PyTorch 训练

```bash
uv run --project local python experiments/search-r1/local/train_torch.py \
  --base-model "$MODEL" --search-backend "$SEARCH_BACKEND" --search-count 3 \
  --max-steps 20 --save-every 5 --questions-per-batch 8 --group-size 8 \
  --lora-rank 32 --learning-rate 4e-5 --beta1 0.9 --beta2 0.95 \
  --temperature 1.0 --top-p 1.0 --max-trajectory-tokens 8192 --seed 42 \
  --run-name "search-r1-qwen35-4b-${SEARCH_BACKEND}-20steps" --swanlab-mode online \
  --output-dir "outputs/search-r1-torch-${SEARCH_BACKEND}-step20"
```

评测用训练目录下的 `step-20`。脚本也会保存 `final`。正式训练改为 `--max-steps 100 --save-every 50`，同步把运行名和输出目录中的步数改为 100。传入 `--resume-state` 和本地 checkpoint 目录可恢复权重、Adam 状态及 Torch 随机数状态。目录须含 `training_state.pt`，其父目录须保留 `run_config.json`。基座、版本、LoRA rank 和 Adam 参数须与原运行相同，并另设输出目录。本次外层步数和数据位置仍从零开始，不保证完整重放原运行。

### 2.2 用 verl 训练

```bash
VERL_DATA="experiments/search-r1/local/data/train-${SEARCH_BACKEND}-step20.jsonl"
uv run --project local python experiments/search-r1/local/prepare_verl.py \
  --max-steps 20 --questions-per-batch 8 --seed 42 \
  --output "$VERL_DATA" &&

SWANLAB_MODE=online SWANLAB_LOG_DIR="$PWD/outputs/search-r1-verl-${SEARCH_BACKEND}-step20/swanlog" \
  uv run --project local bash experiments/search-r1/local/train_ppo.sh \
  "actor_rollout_ref.model.path=$MODEL" actor_rollout_ref.model.lora_rank=32 \
  actor_rollout_ref.actor.optim.lr=4e-5 'actor_rollout_ref.actor.optim.betas=[0.9,0.95]' \
  actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.seed=42 \
  "tutorial.search.backend=$SEARCH_BACKEND" tutorial.search.count=3 \
  tutorial.rollout.max_trajectory_tokens=8192 \
  "data.train_files=$PWD/$VERL_DATA" \
  trainer.total_training_steps=20 data.train_batch_size=8 trainer.save_freq=5 \
  actor_rollout_ref.actor.checkpoint.save_lora_only=false \
  "trainer.experiment_name=search-r1-qwen35-4b-verl-${SEARCH_BACKEND}-20steps" \
  "trainer.default_local_dir=outputs/search-r1-verl-${SEARCH_BACKEND}-step20" \
  'trainer.logger=[console,swanlab]'
```

转换脚本按训练顺序写入 20 个批次。它不接收搜索后端参数，搜索后端由训练命令的 `tutorial.search.backend` 决定。默认示例写入 `train-deepseek-step20.jsonl`，下游通过同一个 `VERL_DATA` 读取。切换为 Wikipedia 时，先设置 `SEARCH_BACKEND=wikipedia`，再完整重跑本节命令。文件名区分搜索后端和训练步数。verl 在单卡上用 FSDP2 训练、用 vLLM 采样，默认不续训。评测用训练目录下的 `global_step_20/actor`。正式训练把转换和训练都改为 100 步，将 `trainer.save_freq` 改为 50，并同步改转换文件名、`data.train_files`、运行名、输出目录和 SwanLab 日志目录。

训练命令保存完整模型分片，供评测脚本导出基座和适配器。磁盘须容纳每次保存的分片及评测时导出的模型。重跑时另设训练目录，避免复用旧导出。

Torch 将 SwanLab 日志写入训练目录下的 `swanlog/`。两种后端都在终端打印训练指标，参见[日志说明](../../../local/LOGGING.md)。

### 2.3 DeepSeek Search：训练 30 步

每步 8 题，每题 8 条轨迹，每 10 步保存一次。

```bash
SEARCH_BACKEND=deepseek
uv run --project local python experiments/search-r1/local/train_torch.py \
  --base-model "$MODEL" --search-backend deepseek --search-count 3 \
  --max-steps 30 --save-every 10 --questions-per-batch 8 --group-size 8 \
  --lora-rank 32 --learning-rate 4e-5 --beta1 0.9 --beta2 0.95 \
  --temperature 1.0 --top-p 1.0 --max-trajectory-tokens 8192 --seed 42 \
  --run-name search-r1-qwen35-4b-deepseek-30steps --swanlab-mode online \
  --output-dir outputs/search-r1-torch-deepseek-step30
```

verl 对应命令如下：

```bash
uv run --project local python experiments/search-r1/local/prepare_verl.py \
  --max-steps 30 --questions-per-batch 8 --seed 42 \
  --output experiments/search-r1/local/data/train-deepseek-step30.jsonl &&

SWANLAB_MODE=online SWANLAB_LOG_DIR="$PWD/outputs/search-r1-verl-deepseek-step30/swanlog" \
  uv run --project local bash experiments/search-r1/local/train_ppo.sh \
  "actor_rollout_ref.model.path=$MODEL" actor_rollout_ref.model.lora_rank=32 \
  actor_rollout_ref.actor.optim.lr=4e-5 'actor_rollout_ref.actor.optim.betas=[0.9,0.95]' \
  actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.seed=42 \
  tutorial.search.backend=deepseek tutorial.search.count=3 \
  tutorial.rollout.max_trajectory_tokens=8192 \
  "data.train_files=$PWD/experiments/search-r1/local/data/train-deepseek-step30.jsonl" \
  trainer.total_training_steps=30 data.train_batch_size=8 trainer.save_freq=10 \
  actor_rollout_ref.actor.checkpoint.save_lora_only=false \
  trainer.experiment_name=search-r1-qwen35-4b-verl-deepseek-30steps \
  trainer.default_local_dir=outputs/search-r1-verl-deepseek-step30 'trainer.logger=[console,swanlab]'
```

## 3. 运行评测

以下 checkpoint 命令评测第 2.1 和 2.2 节的 20 步结果。评测前将 `SEARCH_BACKEND` 设为训练时使用的搜索后端。各组使用同一份基座快照、搜索配置和 70 道开发集题目。以下命令每批处理 16 题，每次搜索最多取 3 条结果，使用对应后端的默认并发和超时。

### 3.1 基座

```bash
uv run --project local python experiments/search-r1/local/eval_torch.py \
  --base-model "$MODEL" --batch-size 16 \
  --search-backend "$SEARCH_BACKEND" --search-count 3 \
  --output "outputs/search-r1-eval/${SEARCH_BACKEND}-base.jsonl"
```

### 3.2 Torch checkpoint

```bash
uv run --project local python experiments/search-r1/local/eval_torch.py \
  --base-model "$MODEL" --batch-size 16 \
  --search-backend "$SEARCH_BACKEND" --search-count 3 \
  --model-path "outputs/search-r1-torch-${SEARCH_BACKEND}-step20/step-20" \
  --output "outputs/search-r1-eval/${SEARCH_BACKEND}-torch-step20.jsonl"
```

### 3.3 verl checkpoint

```bash
uv run --project local bash experiments/search-r1/local/eval_verl.sh \
  "outputs/search-r1-verl-${SEARCH_BACKEND}-step20/global_step_20/actor" \
  --base-model "$MODEL" --batch-size 16 \
  --search-backend "$SEARCH_BACKEND" --search-count 3 \
  --output "outputs/search-r1-eval/${SEARCH_BACKEND}-verl-step20.jsonl"
```

评测正式训练结果时，将训练目录后缀改为 `step100`，checkpoint 改为 `step-100` 或 `global_step_100/actor`，并另设输出文件。JSONL 逐题记录结果，末行是汇总。旧 Evidence 后端的结果不与官方 Search API 的结果混作同一环境比较。

只检查评测流程时，给基座和 checkpoint 命令都加 `--limit 20`。脚本仍先检查开发集是否有 70 题。为试跑另设输出文件，避免覆盖全量结果。

### 3.4 DeepSeek Search 30 步 checkpoint

先用第 3.1 节命令生成 DeepSeek 基座结果。以下命令对应第 2.3 节训练，不复用 20 步 checkpoint。

```bash
uv run --project local python experiments/search-r1/local/eval_torch.py \
  --base-model "$MODEL" --batch-size 16 \
  --search-backend deepseek --search-count 3 \
  --model-path outputs/search-r1-torch-deepseek-step30/step-30 \
  --output outputs/search-r1-eval/deepseek-torch-step30.jsonl

uv run --project local bash experiments/search-r1/local/eval_verl.sh \
  outputs/search-r1-verl-deepseek-step30/global_step_30/actor \
  --base-model "$MODEL" --batch-size 16 \
  --search-backend deepseek --search-count 3 \
  --output outputs/search-r1-eval/deepseek-verl-step30.jsonl

```

## 4. 绘制本次结果

绘图读取评测 JSONL 的末行汇总，展示 Macro EM 和格式率。

### 4.1 Torch 20 步

```bash
uv run --project local python experiments/search-r1/local/plot_results.py \
  --base "outputs/search-r1-eval/${SEARCH_BACKEND}-base.jsonl" \
  --checkpoint "outputs/search-r1-eval/${SEARCH_BACKEND}-torch-step20.jsonl" \
  --output "outputs/search-r1-eval/${SEARCH_BACKEND}-torch-step20.png"
```

### 4.2 verl 20 步

```bash
uv run --project local python experiments/search-r1/local/plot_results.py \
  --base "outputs/search-r1-eval/${SEARCH_BACKEND}-base.jsonl" \
  --checkpoint "outputs/search-r1-eval/${SEARCH_BACKEND}-verl-step20.jsonl" \
  --output "outputs/search-r1-eval/${SEARCH_BACKEND}-verl-step20.png"
```

### 4.3 Torch 30 步

```bash
uv run --project local python experiments/search-r1/local/plot_results.py \
  --base "outputs/search-r1-eval/deepseek-base.jsonl" \
  --checkpoint "outputs/search-r1-eval/deepseek-torch-step30.jsonl" \
  --output "outputs/search-r1-eval/deepseek-torch-step30.png"
```

### 4.4 verl 30 步

```bash
uv run --project local python experiments/search-r1/local/plot_results.py \
  --base "outputs/search-r1-eval/deepseek-base.jsonl" \
  --checkpoint "outputs/search-r1-eval/deepseek-verl-step30.jsonl" \
  --output "outputs/search-r1-eval/deepseek-verl-step30.png"
```
