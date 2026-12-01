# 在本地 GPU 上运行 AgentOPSD

> 完整原理、训练结果与代码拆解请查看 [AgentOPSD Blog](../readme.md)。

用单张 GPU 在 ALFWorld 上训练 Qwen3.5-4B。学生先在没有技能提示的条件下完成任务。教师用同一份权重加上技能提示，复评已经生成的动作。复评分数调整各轮动作在 PPO 中的训练强度。

## 1. 安装依赖

按[共用 uv CUDA 项目](../../../local/README.md#安装)安装依赖。以下命令均从仓库根目录执行。

## 2. 下载 ALFWorld 数据

```bash
uv run --project local alfworld-download \
  --data-dir "$PWD/experiments/agentopsd/datasets/alfworld"
```

训练和评测默认读取该目录，无需额外传入 `--data-root`。

## 3. 查看可用参数

```bash
uv run --project local python experiments/agentopsd/local/train_torch.py --help
uv run --project local python experiments/agentopsd/local/train_verl.py --help
uv run --project local python experiments/agentopsd/local/eval_torch.py --help
uv run --project local python experiments/agentopsd/analysis.py --help
```

## 4. 运行 1-step smoke

用 PyTorch 对一个游戏采样 4 条轨迹，每条最多交互 20 轮。检查学生采样、教师复评、优势计算和保存。输出目录已存在时会报错退出；重跑请用 `--output-dir` 指定新目录。

```bash
uv run --project local python experiments/agentopsd/local/train_torch.py \
  --max-steps 1 --tasks-per-update 1 --group-size 4 --max-turns 20 \
  --teacher-concurrency 4 \
  --save-every 1 --seed 3 --loss-reduction sum \
  --run-name agentopsd-smoke --swanlab-mode disabled \
  --output-dir outputs/agentopsd-smoke
```

脚本保存 `outputs/agentopsd-smoke/step-1/` 和 `outputs/agentopsd-smoke/final/`。四条轨迹全成功或全失败时，这一步不更新参数，仍会保存。可提高 `--tasks-per-update`，让每步采样更多游戏。

## 5. 启动 80-step 正式训练

每步取 16 个游戏，每个游戏采样 8 条轨迹。游戏成功记 1 分，失败记 0 分。无效动作单独统计，不扣奖励。训练只使用模型生成的动作 token。教师调整各轮的训练强度，不改变整条轨迹优势的正负。`--teacher-concurrency` 限制教师评分任务数，不等于单张 GPU 同时执行的前向数。

两个后端都要求 `--loss-reduction`。这里用 `sum` 对参与训练的 token 损失求和。`token_mean` 还会除以这些 token 的数量。

正式训练在线记录到 SwanLab 的 `agentic-rl-lab-agentopsd` 项目。在启动选定后端前登录一次：

```bash
uv run --project local swanlab login
```

选择下列一个后端。训练输出目录已存在时会报错退出；重跑请用 `--output-dir` 指定新目录。

### 5.1 用 PyTorch 训练

```bash
uv run --project local python experiments/agentopsd/local/train_torch.py \
  --base-model Qwen/Qwen3.5-4B --lora-rank 32 \
  --max-steps 80 --tasks-per-update 16 --group-size 8 --max-turns 50 \
  --max-trajectory-tokens 14336 --max-action-tokens 512 \
  --temperature 1.0 --top-p 1.0 --teacher-concurrency 16 \
  --gamma 0.95 --reshape-lambda 0.5 --weight-bound 0.2 \
  --ppo-clip-low 0.8 --ppo-clip-high 1.24 --learning-rate 4e-6 \
  --save-every 40 --seed 42 --loss-reduction sum \
  --run-name agentopsd-alfworld-qwen35-4b-torch --swanlab-project agentic-rl-lab-agentopsd \
  --swanlab-mode online --output-dir outputs/agentopsd-torch
```

在 `outputs/agentopsd-torch/` 下，脚本保存 `step-40/`、`step-80/` 和 `final/`。

### 5.2 用 verl 训练

```bash
uv run --project local torchrun --standalone --nproc_per_node=1 \
  experiments/agentopsd/local/train_verl.py \
  --base-model Qwen/Qwen3.5-4B --lora-rank 32 \
  --max-steps 80 --tasks-per-update 16 --group-size 8 --max-turns 50 \
  --max-trajectory-tokens 14336 --max-action-tokens 512 \
  --temperature 1.0 --top-p 1.0 --teacher-concurrency 16 \
  --gamma 0.95 --reshape-lambda 0.5 --weight-bound 0.2 \
  --ppo-clip-low 0.8 --ppo-clip-high 1.24 --learning-rate 4e-6 \
  --save-every 40 --seed 42 --loss-reduction sum \
  --run-name agentopsd-alfworld-qwen35-4b-verl --swanlab-project agentic-rl-lab-agentopsd \
  --swanlab-mode online --output-dir outputs/agentopsd-verl
```

在 `outputs/agentopsd-verl/` 下，脚本分别将适配器导出到 `global_step_40/actor/adapter/`、`global_step_80/actor/adapter/` 和 `final/actor/adapter/`。

## 6. 快速检查评测链路

评测不注入技能。先用两个划分各 2 个游戏检查输出。

```bash
uv run --project local python experiments/agentopsd/local/eval_torch.py \
  --base-model Qwen/Qwen3.5-4B --split all --limit-per-split 2 --games-per-batch 2 \
  --temperature 0.01 --seed 42 --swanlab-mode disabled \
  --output outputs/agentopsd-eval/base-smoke.jsonl
```

## 7. 完整评测基座模型

默认数据中，`--split all` 覆盖 140 个 `valid_seen` 游戏和 134 个 `valid_unseen` 游戏。若训练时用 `--revision` 固定了模型版本，评测基座和 checkpoint 时传入同一版本。

```bash
uv run --project local python experiments/agentopsd/local/eval_torch.py \
  --base-model Qwen/Qwen3.5-4B --split all --games-per-batch 16 \
  --temperature 0.01 --seed 42 --swanlab-mode disabled \
  --output outputs/agentopsd-eval/base-qwen35-4b-eval.jsonl
```

## 8. 评测自己的 checkpoint

将 `--model-path` 替换为训练日志打印的适配器目录。PyTorch 和 verl 分别写入 `outputs/agentopsd-eval/torch/` 和 `outputs/agentopsd-eval/verl/`。

### 8.1 PyTorch checkpoint

```bash
uv run --project local python experiments/agentopsd/local/eval_torch.py \
  --base-model Qwen/Qwen3.5-4B --model-path '<本地 PyTorch adapter 目录>' \
  --split all --games-per-batch 16 --temperature 0.01 --seed 42 \
  --swanlab-mode disabled --output outputs/agentopsd-eval/torch/checkpoint-eval-step80.jsonl
```

### 8.2 verl checkpoint

```bash
uv run --project local python experiments/agentopsd/local/eval_torch.py \
  --base-model Qwen/Qwen3.5-4B --model-path '<本地 verl adapter 目录>' \
  --split all --games-per-batch 16 --temperature 0.01 --seed 42 \
  --swanlab-mode disabled --output outputs/agentopsd-eval/verl/checkpoint-eval-step80.jsonl
```

若只运行了第 4 步，把 PyTorch 命令的 `--model-path` 改为 `outputs/agentopsd-smoke/final/`，另取输出名。评测每局写一条 JSONL，最后一行是汇总。脚本默认拒绝覆盖已有文件。确需覆盖时，添加 `--overwrite-output`。

## 9. 评测第 40 步，对照第 80 步

运行与第 8 步相同的后端。两次评测使用相同的游戏、批量、采样参数和种子。

### 9.1 PyTorch checkpoint

```bash
uv run --project local python experiments/agentopsd/local/eval_torch.py \
  --base-model Qwen/Qwen3.5-4B --model-path outputs/agentopsd-torch/step-40 \
  --split all --games-per-batch 16 --temperature 0.01 --seed 42 \
  --swanlab-mode disabled --output outputs/agentopsd-eval/torch/checkpoint-eval-step40.jsonl
```

### 9.2 verl checkpoint

```bash
uv run --project local python experiments/agentopsd/local/eval_torch.py \
  --base-model Qwen/Qwen3.5-4B --model-path outputs/agentopsd-verl/global_step_40/actor/adapter \
  --split all --games-per-batch 16 --temperature 0.01 --seed 42 \
  --swanlab-mode disabled --output outputs/agentopsd-eval/verl/checkpoint-eval-step40.jsonl
```

## 10. 生成 checkpoint 对比图

运行已完成评测的后端对应的命令。符号链接让绘图脚本从后端目录读取第 7 步的基座结果，不重复评测。三份结果必须包含同一组游戏。

### 10.1 PyTorch

```bash
(
  [ outputs/agentopsd-eval/base-qwen35-4b-eval.jsonl -ef outputs/agentopsd-eval/torch/base-qwen35-4b-eval.jsonl ] ||
    ln -s ../base-qwen35-4b-eval.jsonl outputs/agentopsd-eval/torch/
) && uv run --project local python experiments/agentopsd/analysis.py \
  --result-dir outputs/agentopsd-eval/torch --output outputs/agentopsd-eval/torch/checkpoints.png --dpi 300
```

### 10.2 verl

```bash
(
  [ outputs/agentopsd-eval/base-qwen35-4b-eval.jsonl -ef outputs/agentopsd-eval/verl/base-qwen35-4b-eval.jsonl ] ||
    ln -s ../base-qwen35-4b-eval.jsonl outputs/agentopsd-eval/verl/
) && uv run --project local python experiments/agentopsd/analysis.py \
  --result-dir outputs/agentopsd-eval/verl --output outputs/agentopsd-eval/verl/checkpoints.png --dpi 300
```

## 11. 附录：本章文件

| 文件 | 作用 |
| --- | --- |
| [train_torch.py](train_torch.py) / [train_verl.py](train_verl.py) | 运行训练并保存结果 |
| [eval_torch.py](eval_torch.py) | 评测不带技能提示的模型 |
| [task.py](task.py) | 采样、复评并构造训练样本 |
