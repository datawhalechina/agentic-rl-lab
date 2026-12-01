# 在本地 GPU 上运行 TEMPO

用单张 GPU 在 ALFWorld 上训练 TEMPO。Qwen3.5-4B 用两种提示完成两项任务：选择动作（actor）和估计回报（critic）。热身只训练估值，TD 阶段再同时使用两种训练信号。

## 1. 安装依赖

使用[共用 uv CUDA 项目](../../../local/README.md#安装)。从仓库根目录运行本页命令。

## 2. 下载 ALFWorld 数据

```bash
uv run --project local alfworld-download \
  --data-dir "$PWD/experiments/tempo/datasets/alfworld"
```

训练默认读取这个目录的 `train` 划分，评测读取验证划分。使用其他目录时，在两类命令中都传入 `--data-root`。

## 3. 冒烟测试：热身 4 步、TD 4 步

冒烟测试和正式训练都在线记录到 SwanLab 的 `agentic-rl-lab-tempo` 项目，训练前登录一次。输出目录已存在时会报错退出；重跑请用 `--output-dir` 指定新目录。

```bash
uv run --project local swanlab login
```

### 3.1 用 PyTorch 训练

```bash
uv run --project local python experiments/tempo/local/train_torch.py \
  --warmup-updates 4 --td-updates 4 \
  --warmup-games-per-batch 4 --states-per-batch 4 \
  --branches 4 --critic-samples 4 --endpoint-samples 1 \
  --loss-reduction sum --save-every 10 \
  --swanlab-mode online --run-name tempo-torch-smoke \
  --output-dir outputs/tempo-torch-smoke
```

### 3.2 用 verl 训练

```bash
uv run --project local torchrun --standalone --nproc_per_node=1 \
  experiments/tempo/local/train_verl.py \
  --warmup-updates 4 --td-updates 4 \
  --warmup-games-per-batch 4 --states-per-batch 4 \
  --branches 4 --critic-samples 4 --endpoint-samples 1 \
  --loss-reduction sum --save-every 10 \
  --swanlab-mode online --run-name tempo-verl-smoke \
  --output-dir outputs/tempo-verl-smoke
```

短测共 8 步。正常结束后，PyTorch 保存到 `outputs/tempo-torch-smoke/final/`，verl 的适配器在 `outputs/tempo-verl-smoke/final/actor/adapter/`。两条命令均不触发第 10 步的中间保存。

## 4. 正式训练：热身 4 步、TD 40 步

分支到达段边界且估值提示未超预算时，对分支终点采样 2 次。估值取解析成功结果的均值，两次均无法解析时取 0。

### 4.1 用 PyTorch 训练

```bash
uv run --project local python experiments/tempo/local/train_torch.py \
  --warmup-updates 4 --td-updates 40 \
  --warmup-games-per-batch 4 --states-per-batch 4 \
  --branches 4 --critic-samples 4 --endpoint-samples 2 \
  --loss-reduction sum --save-every 10 \
  --swanlab-mode online --run-name tempo-torch \
  --output-dir outputs/tempo-torch
```

### 4.2 用 verl 训练

```bash
uv run --project local torchrun --standalone --nproc_per_node=1 \
  experiments/tempo/local/train_verl.py \
  --warmup-updates 4 --td-updates 40 \
  --warmup-games-per-batch 4 --states-per-batch 4 \
  --branches 4 --critic-samples 4 --endpoint-samples 2 \
  --loss-reduction sum --save-every 10 \
  --swanlab-mode online --run-name tempo-verl \
  --output-dir outputs/tempo-verl
```

### 4.3 保存周期和采样参数

两个后端都从热身开始累计步数，只在 TD 阶段保存中间 checkpoint。上面的命令在累计第 10、20、30、40 步保存。PyTorch 的中间适配器在 `outputs/tempo-torch/step-<N>/`。verl 的中间适配器在 `outputs/tempo-verl/global_step_<N>/actor/adapter/`。将 `--save-every` 设为 0 可关闭中间保存，不影响最终保存。

两个阶段各至少运行 1 步。每步热身选 4 局新游戏，每局采 4 条完整轨迹。每步 TD 取 4 个起点，每个起点采 4 条动作分支和 4 条用于组内比较的估值样本。每段最多交互 10 轮，单局上限 50 轮。单局上限必须是段长的整数倍。训练默认每条轨迹最多 12,000 个 token，每轮动作和每次估值各最多生成 512 个 token。

两个后端都要求显式选择 `--loss-reduction`。示例使用 `sum` 对有效 token 的损失求和；`token_mean` 则取平均。生成显存不足时，可以调小 `--generation-physical-batch-size`，不会改变每个起点的采样数。

TD 首轮从新游戏取起点。后续优先用内存状态库里的分支终点，不足时用新游戏补齐。checkpoint 不保存状态库；用 `--adapter-path` 初始化权重也不会恢复阶段进度或取题位置。

## 5. 评测基座模型

评测只运行 actor，统计完整游戏的成功率，不报告估值误差。比较训练前后的结果时，用同一基座、同一版本和同一数据目录。`--split all` 评测 `valid_seen` 和 `valid_unseen`。每局最多 50 轮，每轮最多生成 512 个 token。

```bash
uv run --project local python experiments/tempo/local/eval_torch.py \
  --base-model Qwen/Qwen3.5-4B --split all \
  --output outputs/tempo-eval/base.jsonl --swanlab-mode disabled
```

## 6. 评测训练结果

以下路径对应第 4 节的最终适配器。评测命令关闭 SwanLab 记录。

### 6.1 PyTorch

```bash
uv run --project local python experiments/tempo/local/eval_torch.py \
  --split all --model-path outputs/tempo-torch/final \
  --output outputs/tempo-eval/torch.jsonl --swanlab-mode disabled
```

### 6.2 verl

```bash
uv run --project local python experiments/tempo/local/eval_torch.py \
  --split all --model-path outputs/tempo-verl/final/actor/adapter \
  --output outputs/tempo-eval/verl.jsonl --swanlab-mode disabled
```

若只运行了第 3 节，将对应的 `--model-path` 改为短测的最终适配器目录，并在结果文件名中加上 `-smoke`。JSONL 每局一条记录，最后一行是汇总。默认拒绝覆盖已有文件。重跑时换一个文件名，或添加 `--overwrite-output`。

## 7. 附录：本章文件

- [task.py](task.py)：热身从完整轨迹构造估值样本，TD 从分支构造训练样本并返回可续接的终点。
- [train_torch.py](train_torch.py) / [train_verl.py](train_verl.py)：运行两个阶段并保存结果。
- [eval_torch.py](eval_torch.py)：调用完整游戏评测。
