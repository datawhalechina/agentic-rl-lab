# 用 Qwen3.5-4B 训练 GRPO

用单张 GPU 在 GSM8K 上运行 [GRPO](../readme.md)。同一道题生成多条回答，每条回答的优势等于它的奖励减去组内平均奖励。

按[本地 CUDA 项目](../../../local/README.md)安装依赖，从仓库根目录执行以下命令。PyTorch 启动脚本从 `MODEL_DIR` 读取模型标识或本地快照目录，verl 命令直接指定模型标识。下面使用 `Qwen/Qwen3.5-4B`。

```bash
export MODEL_DIR=Qwen/Qwen3.5-4B
```

## 1. 准备数据

PyTorch 在首次读取时下载 `openai/gsm8k` 的训练集。如果用 verl，先执行下面的命令，将同一份训练集转换成 `experiments/grpo/local/data/train.jsonl`。

```bash
uv run --project local python -m experiments.grpo.local.prepare_verl --source-script 01-demo-sync.py
```

`--source-script` 默认用 `01-demo-sync.py`。本地选择 `02-demo-async.py` 时，提示词、默认 SwanLab 项目和本地采样流程均不变。`03-grpo.py` 使用自己的题面后缀和项目 `agentic-rl-lab-grpo-tashan`。PyTorch 在训练时指定来源，verl 在转换数据时指定。若转换结果用 `--output` 另存为 `experiments/grpo/local/data/train-03.jsonl`，训练时加上 `"data.train_files=$PWD/experiments/grpo/local/data/train-03.jsonl"`。

## 2. 启动训练

主例和损失对照都在线记录指标，运行前登录一次 SwanLab。

```bash
uv run --project local swanlab login
```

### 2.1 用 PyTorch 训练

```bash
uv run --project local bash experiments/grpo/local/run_torch.sh \
  --steps 10 --batch-size 4 --group-size 8 --max-tokens 512 \
  --loss-fn importance_sampling --swanlab-mode online
```

脚本在 `outputs/grpo-torch/final/` 中保存 LoRA 适配器、tokenizer 和 `training_state.pt`。默认不写中间 checkpoint。输出目录已存在时会报错退出；重跑请用 `--output-dir` 指定新目录。

脚本默认要求严格匹配 LoRA 目标模块。换模型时，按实际模块名调整 `--target-modules`。

### 2.2 用 verl 训练

verl 用 vLLM 生成回答。下面用[本章配置](verl.yaml)从头训练，将第 10 步的 actor checkpoint 写到 `outputs/grpo-verl/global_step_10/actor/`。重跑时修改 `out`，训练和日志会使用新目录。

```bash
(
  out="$PWD/outputs/grpo-verl"
  if [[ -e "$out" || -L "$out" ]]; then
    printf '输出目录已存在：%s\n' "$out" >&2
    exit 1
  fi
  CONFIG_NAME=verl SWANLAB_MODE=online SWANLAB_LOG_DIR="$out/swanlog" \
    uv run --project local bash experiments/grpo/local/train_ppo.sh \
    actor_rollout_ref.model.path=Qwen/Qwen3.5-4B \
    trainer.total_training_steps=10 trainer.save_freq=10 \
    data.train_batch_size=4 actor_rollout_ref.rollout.n=8 data.max_response_length=512 \
    actor_rollout_ref.actor.policy_loss.loss_mode=tutorial_grpo_is \
    "trainer.default_local_dir=$out" 'trainer.logger=[console,swanlab]'
)
```

### 2.3 比较损失函数：各 30 步

每组使用相同的模型和采样参数，在线记录，并另设输出目录。

#### 2.3.1 用 PyTorch 比较损失函数

```bash
uv run --project local bash experiments/grpo/local/run_torch.sh \
  --steps 30 --batch-size 4 --group-size 8 --max-tokens 512 \
  --loss-fn importance_sampling --swanlab-mode online --output-dir outputs/grpo-torch-30-is &&

uv run --project local bash experiments/grpo/local/run_torch.sh \
  --steps 30 --batch-size 4 --group-size 8 --max-tokens 512 \
  --loss-fn ppo --swanlab-mode online --output-dir outputs/grpo-torch-30-ppo &&

uv run --project local bash experiments/grpo/local/run_torch.sh \
  --steps 30 --batch-size 4 --group-size 8 --max-tokens 512 \
  --loss-fn cispo --swanlab-mode online --output-dir outputs/grpo-torch-30-cispo
```

#### 2.3.2 用 verl 比较损失函数

verl 使用同一份准备好的 GSM8K 数据，其他参数固定，只换损失函数。

```bash
CONFIG_NAME=verl SWANLAB_MODE=online SWANLAB_LOG_DIR="$PWD/outputs/grpo-verl-30-is/swanlog" \
  uv run --project local bash experiments/grpo/local/train_ppo.sh \
  actor_rollout_ref.model.path=Qwen/Qwen3.5-4B \
  trainer.total_training_steps=30 trainer.save_freq=30 \
  data.train_batch_size=4 actor_rollout_ref.rollout.n=8 data.max_response_length=512 \
  actor_rollout_ref.actor.policy_loss.loss_mode=tutorial_grpo_is \
  trainer.experiment_name=grpo-verl-30-is \
  "trainer.default_local_dir=$PWD/outputs/grpo-verl-30-is" 'trainer.logger=[console,swanlab]'

CONFIG_NAME=verl SWANLAB_MODE=online SWANLAB_LOG_DIR="$PWD/outputs/grpo-verl-30-ppo/swanlog" \
  uv run --project local bash experiments/grpo/local/train_ppo.sh \
  actor_rollout_ref.model.path=Qwen/Qwen3.5-4B \
  trainer.total_training_steps=30 trainer.save_freq=30 \
  data.train_batch_size=4 actor_rollout_ref.rollout.n=8 data.max_response_length=512 \
  actor_rollout_ref.actor.policy_loss.loss_mode=tutorial_grpo_ppo \
  trainer.experiment_name=grpo-verl-30-ppo \
  "trainer.default_local_dir=$PWD/outputs/grpo-verl-30-ppo" 'trainer.logger=[console,swanlab]'

CONFIG_NAME=verl SWANLAB_MODE=online SWANLAB_LOG_DIR="$PWD/outputs/grpo-verl-30-cispo/swanlog" \
  uv run --project local bash experiments/grpo/local/train_ppo.sh \
  actor_rollout_ref.model.path=Qwen/Qwen3.5-4B \
  trainer.total_training_steps=30 trainer.save_freq=30 \
  data.train_batch_size=4 actor_rollout_ref.rollout.n=8 data.max_response_length=512 \
  actor_rollout_ref.actor.policy_loss.loss_mode=tutorial_grpo_cispo \
  actor_rollout_ref.actor.loss_agg_mode=token-sum \
  trainer.experiment_name=grpo-verl-30-cispo \
  "trainer.default_local_dir=$PWD/outputs/grpo-verl-30-cispo" 'trainer.logger=[console,swanlab]'
```

各组 actor checkpoint 分别保存在对应输出目录的 `global_step_30/actor/`。重跑时为该组另设 `trainer.default_local_dir` 和 `SWANLAB_LOG_DIR`。

PyTorch 默认将损失按 token 求和（`sum`），verl 主例默认对参与训练的 token 求均值（`token-mean`）。如需在 verl 中使用与 PyTorch 一致的归约，传 `actor_rollout_ref.actor.loss_agg_mode=token-sum`。训练入口的 CISPO 只支持求和。

### 2.4 单遍读完训练集（可选）

PyTorch 传 `--all-data`，verl 在本章配置下传 `tutorial_all_data=true`。verl 的最后一批保留剩余题目；该批回答数必须能被数据并行卡数和 `actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu` 的乘积整除，否则训练报错。

### 2.5 调整显存用量

PyTorch 默认将本步所有回答一起生成。显存不足时，可用 `--generation-physical-batch-size` 减少一次生成的回答数，不改变每题的回答数。`--microbatch-size` 指定每次计算梯度的回答数，默认为 1。

## 3. 运行评测

本章没有独立评测入口。训练时在终端查看指标，在线模式下也可在 SwanLab 查看。整步优势全为零时，PyTorch 和 verl 本章配置都跳过参数更新：PyTorch 看 `train/optimizer_updates` 是否增加，verl 看 `tutorial/skipped_zero_signal` 是否为 `1`。verl 本章配置遇到回答数不足的题组会报错，不会补采。各指标见[日志说明](../../../local/LOGGING.md)。

如需检查 PyTorch 适配器能否加载，按[重载说明](../../../local/README.md)使用训练输出下的 `final/`。PyTorch 入口不读取 `training_state.pt` 续训。

### 3.1 附：阅读代码

从 [train_torch.py](train_torch.py) 的 `main` 开始。`collect_rollouts` 收集生成结果、评分并计算组内优势。`update_policy` 用当前策略的带梯度 logprob 和生成时保存的旧 logprob 计算[损失](loss.py)。

采样参数固定为 `--temperature 1`、`--top-p 1` 和 `--top-k -1`，入口会拒绝其他取值。当前 logprob 从原始模型 logits 计算；如果改变采样分布，当前 logprob 也必须使用相同的 logits 处理规则。
