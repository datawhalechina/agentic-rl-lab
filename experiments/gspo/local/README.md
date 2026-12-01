# 用 Qwen3.5-4B 训练 GSPO

在 DAPO-Math 上训练 [GSPO](../readme.md)，再用 AIME25 评测基座模型和 LoRA 适配器。

按[本地 CUDA 项目](../../../local/README.md)安装依赖，从仓库根目录执行以下命令。训练和基座评测均使用模型标识 `Qwen/Qwen3.5-4B`。

## 1. 下载数据

```bash
uv run --project local python experiments/gspo/prepare_data.py
```

脚本将 DAPO-Math 去重，并剔除答案冲突的题。训练集写入 `experiments/gspo/datasets/train.jsonl`，另留 50 题到 `dev.jsonl`。AIME25 保存到同目录下的 `aime_2025/`。PyTorch 直接读取 `train.jsonl`。如果用 verl，再把训练集转换为 `experiments/gspo/local/data/train.jsonl`：

```bash
uv run --project local python -m experiments.gspo.local.prepare_verl
```

## 2. 启动训练

先登录一次 SwanLab，再选一个后端训练并在线记录指标。

```bash
uv run --project local swanlab login
```

### 2.1 用 PyTorch 训练

```bash
uv run --project local python experiments/gspo/local/train_torch.py \
  --base-model Qwen/Qwen3.5-4B --max-steps 100 --groups-per-step 8 --group-size 8 \
  --max-prompt-tokens 2048 --max-tokens 4096 --save-every 20 \
  --swanlab-mode online --output-dir outputs/gspo-torch-100
```

周期 checkpoint 写到 `step-N/`。正常结束时，脚本还将 LoRA 适配器、tokenizer 和训练状态保存到 `outputs/gspo-torch-100/final/`。输出目录已存在时会报错退出；重跑请用 `--output-dir` 指定新目录。整步没有训练信号时，可查看 `train/update_skipped`。

### 2.2 用 verl 训练

```bash
(
  out="$PWD/outputs/gspo-verl"
  if [[ -e "$out" ]]; then
    printf '输出目录已存在：%s\n' "$out" >&2
    exit 1
  fi
  CONFIG_NAME=verl SWANLAB_MODE=online SWANLAB_LOG_DIR="$out/swanlog" \
    uv run --project local bash experiments/gspo/local/train_ppo.sh \
    actor_rollout_ref.model.path=Qwen/Qwen3.5-4B \
    trainer.total_training_steps=100 data.train_batch_size=8 actor_rollout_ref.rollout.n=8 \
    data.max_prompt_length=2048 data.max_response_length=4096 \
    actor_rollout_ref.actor.checkpoint.save_lora_only=false \
    "trainer.default_local_dir=$out" trainer.save_freq=20 'trainer.logger=[console,swanlab]'
)
```

第 100 步的 actor checkpoint 位于 `outputs/gspo-verl/global_step_100/actor/`。此命令保存完整模型分片，供评测入口导出基座和适配器，因此每个 checkpoint 比默认的 LoRA 分片占用更多空间。重复运行时，修改上面的 `out`，避免复用旧 checkpoint 和导出目录。verl 在独立进程中判分。整步优势为零时跳过参数更新，可查看 `tutorial/skipped_zero_signal`。

## 3. 运行 AIME25 评测

若训练时改了输出目录，评测 PyTorch 时换成新目录下的 `final/`。评测 verl 时使用新目录下相应步数的 `actor/`。两种情况都为本次评测另设 `--output`。

命令将逐题结果和汇总写入 JSONL。

### 3.1 评测基座模型

```bash
uv run --project local python -m experiments.gspo.local.eval_torch \
  --base-model Qwen/Qwen3.5-4B
```

### 3.2 评测 PyTorch 训练结果

```bash
uv run --project local python -m experiments.gspo.local.eval_torch \
  --model-path outputs/gspo-torch-100/final \
  --output eval-results/aime25-gspo-torch-step100.jsonl
```

### 3.3 评测 verl 训练结果

```bash
uv run --project local bash experiments/gspo/local/eval_verl.sh \
  outputs/gspo-verl/global_step_100/actor \
  --output eval-results/aime25-gspo-verl-step100.jsonl
```

没有现成适配器时，脚本在 `actor/export/` 下导出基座和适配器，`actor/` 须可写。若导出中断，先移走未完成的 `actor/export/` 目录。只含 LoRA 分片的旧 checkpoint 不能用这条路径导出完整基座。也可直接传入已有的 PEFT 适配器目录。若需要更新适配器记录的基座路径，适配器目录也须可写。

### 3.4 附：损失如何计算

每步对每道题采样一次，不补采。[loss.py](loss.py) 按整条回答的有效 token 计算序列比率，再按序列裁剪。PyTorch 用各题计划生成的回答数之和作分母，保留不完整组的缺额。verl 主配置以整步回答数为分母，有题组回答数不足或出现空回答时会报错。两个后端都把组内奖励相同的回答计入分母。

verl 主配置的 `clip_ratio_low` 和 `clip_ratio_high` 必须与 [loss.py](loss.py) 中的 `CLIP_LOW` 和 `CLIP_HIGH` 一致，当前值分别为 `0.0003` 和 `0.0004`。配置中的 `loss_agg_mode` 必须为 `seq-mean-token-mean`。
