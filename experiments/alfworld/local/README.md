# 在本地 GPU 上运行 ALFWorld

> 完整原理、训练结果与代码拆解请查看 [ALFWorld Agentic RL Blog](../readme.md)。

用单张 GPU 训练 Qwen3.5-4B 在 ALFWorld 中完成家务任务。模型用工具执行 `go`、`take`、`open` 等动作。训练结束后，用同一组游戏评测基座模型和 checkpoint。

## 1. 安装依赖

按[共用 uv CUDA 项目](../../../local/README.md#安装)安装依赖。以下命令均从仓库根目录执行。

## 2. 下载 ALFWorld 数据

```bash
uv run --project local alfworld-download \
  --data-dir "$PWD/experiments/alfworld/datasets/alfworld"
```

训练和评测默认读取这个目录。训练使用 `train` 划分。若更换数据目录，训练和评测都要传入同一个 `--data-root`。

## 3. 运行 1-step 验证

用 PyTorch 对一个游戏采样 8 条轨迹，每条最多交互 10 轮。输出目录已存在时会报错退出；重跑请用 `--output-dir` 指定新目录。

```bash
uv run --project local python experiments/alfworld/local/train_torch.py \
  --max-steps 1 --games-per-batch 1 --group-size 8 --max-episode-steps 10 \
  --save-every 0 --loss-reduction sum \
  --run-name alfworld-smoke --swanlab-mode disabled \
  --output-dir outputs/alfworld-smoke
```

`--save-every 0` 只关闭中间保存。即使组内奖励相同、没有更新参数，脚本也会把最终适配器保存到 `outputs/alfworld-smoke/final/`。

## 4. 启动 80-step 正式训练

每步取 8 个游戏，每个游戏采样 8 条轨迹。游戏成功记 1 分，失败记 0 分。每次无效动作扣 0.1 分，不截断奖励。正式配置每局最多 50 轮，因此奖励上限为 1，下界为 -5。PPO 用组内奖励减均值作为优势，只用模型生成的 token 更新。

两个后端都要求 `--loss-reduction`。`sum` 对参与训练的 token 损失求和。`token_mean` 还会除以这些 token 的数量。

正式训练在线记录到 SwanLab 的 `agentic-rl-lab-alfworld` 项目。在启动选定后端前登录一次：

```bash
uv run --project local swanlab login
```

选择下列一个后端。训练输出目录已存在时会报错退出；重跑请用 `--output-dir` 指定新目录。

### 4.1 用 PyTorch 训练

```bash
uv run --project local python experiments/alfworld/local/train_torch.py \
  --base-model Qwen/Qwen3.5-4B \
  --max-steps 80 --games-per-batch 8 --group-size 8 --max-episode-steps 50 \
  --max-trajectory-tokens 12000 --max-assistant-tokens 2048 \
  --temperature 1.0 --top-p 1.0 --learning-rate 1e-6 \
  --save-every 20 --loss-reduction sum \
  --run-name alfworld-agent-rl-qwen35-4b-torch --swanlab-mode online \
  --output-dir outputs/alfworld-torch
```

每 20 步保存到 `outputs/alfworld-torch/step-<步数>/`。训练结束时另存 `outputs/alfworld-torch/final/`。

### 4.2 用 verl 训练

```bash
uv run --project local torchrun --standalone --nproc_per_node=1 \
  experiments/alfworld/local/train_verl.py \
  --base-model Qwen/Qwen3.5-4B \
  --max-steps 80 --games-per-batch 8 --group-size 8 --max-episode-steps 50 \
  --max-trajectory-tokens 12000 --max-assistant-tokens 2048 \
  --temperature 1.0 --top-p 1.0 --learning-rate 1e-6 \
  --save-every 20 --loss-reduction sum \
  --run-name alfworld-agent-rl-qwen35-4b-verl --swanlab-mode online \
  --output-dir outputs/alfworld-verl
```

每 20 步导出 `outputs/alfworld-verl/global_step_<步数>/actor/adapter/`。训练结束时另存 `outputs/alfworld-verl/final/actor/adapter/`。

## 5. 评测基座模型

默认数据中，`--split all` 覆盖 140 个 `valid_seen` 游戏和 134 个 `valid_unseen` 游戏。若训练时用 `--revision` 固定了模型版本，评测基座和 checkpoint 时传入同一版本。

```bash
uv run --project local python experiments/alfworld/local/eval_torch.py \
  --base-model Qwen/Qwen3.5-4B --split all --games-per-batch 16 \
  --temperature 0.01 --seed 42 --swanlab-mode disabled \
  --output outputs/alfworld-eval/base-qwen35-4b-eval.jsonl
```

## 6. 评测 checkpoint

选择已完成训练的后端。下面以第 80 步 checkpoint 为例。PyTorch 和 verl 分别将评测结果写入 `outputs/alfworld-eval/torch/` 和 `outputs/alfworld-eval/verl/`。

### 6.1 PyTorch checkpoint

```bash
uv run --project local python experiments/alfworld/local/eval_torch.py \
    --base-model Qwen/Qwen3.5-4B --model-path '<本地 PyTorch adapter 目录>' \
    --split all --games-per-batch 16 --temperature 0.01 --seed 42 \
    --swanlab-mode disabled --output outputs/alfworld-eval/torch/checkpoint-80steps.jsonl
```

### 6.2 verl checkpoint

```bash
uv run --project local python experiments/alfworld/local/eval_torch.py \
    --base-model Qwen/Qwen3.5-4B --model-path '<本地 verl adapter 目录>' \
    --split all --games-per-batch 16 --temperature 0.01 --seed 42 \
    --swanlab-mode disabled --output outputs/alfworld-eval/verl/checkpoint-80steps.jsonl
```

评测每局写一条 JSONL，最后一行是汇总。脚本默认拒绝覆盖已有文件。确需覆盖时，添加 `--overwrite-output`。

## 7. 生成评测图

绘图需要同一组游戏的三份结果：基座、第 40 步和第 80 步。先运行所用后端的第 40 步评测命令，再绘图。

运行已完成评测的后端对应的命令。符号链接让绘图脚本从后端目录读取第 5 步的基座结果，不重复评测。绘图脚本要求三份结果的 `base_model` 一致，并核对各划分的游戏数量，不核对游戏 ID。比较时请使用同一份数据。

### 7.1 PyTorch

```bash
uv run --project local python experiments/alfworld/local/eval_torch.py \
  --base-model Qwen/Qwen3.5-4B --model-path outputs/alfworld-torch/step-40 \
  --split all --games-per-batch 16 --temperature 0.01 --seed 42 \
  --swanlab-mode disabled --output outputs/alfworld-eval/torch/checkpoint-40steps.jsonl
```

```bash
(
  [ outputs/alfworld-eval/base-qwen35-4b-eval.jsonl -ef outputs/alfworld-eval/torch/base-qwen35-4b-eval.jsonl ] ||
    ln -s ../base-qwen35-4b-eval.jsonl outputs/alfworld-eval/torch/
) && uv run --project local python experiments/alfworld/analysis.py \
  --result-dir outputs/alfworld-eval/torch --output outputs/alfworld-eval/torch/checkpoints.png
```

### 7.2 verl

```bash
uv run --project local python experiments/alfworld/local/eval_torch.py \
  --base-model Qwen/Qwen3.5-4B --model-path outputs/alfworld-verl/global_step_40/actor/adapter \
  --split all --games-per-batch 16 --temperature 0.01 --seed 42 \
  --swanlab-mode disabled --output outputs/alfworld-eval/verl/checkpoint-40steps.jsonl
```

```bash
(
  [ outputs/alfworld-eval/base-qwen35-4b-eval.jsonl -ef outputs/alfworld-eval/verl/base-qwen35-4b-eval.jsonl ] ||
    ln -s ../base-qwen35-4b-eval.jsonl outputs/alfworld-eval/verl/
) && uv run --project local python experiments/alfworld/analysis.py \
  --result-dir outputs/alfworld-eval/verl --output outputs/alfworld-eval/verl/checkpoints.png
```

## 8. 附录：本章文件

| 文件 | 作用 |
| --- | --- |
| [train_torch.py](train_torch.py) / [train_verl.py](train_verl.py) | 采样、训练并保存 |
| [eval_torch.py](eval_torch.py) | 评测两个游戏划分，保存轨迹和汇总 |
| [task.py](task.py) | 选取游戏、采样并汇总指标 |
| [trajectory.py](trajectory.py) | 将轨迹转换为训练 token，保留环境反馈作为上下文 |
