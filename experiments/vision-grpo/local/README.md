# 在本地 GPU 上运行 Vision-GRPO

用单张 GPU 训练 Qwen3.5-4B 解答 GeoQA 图文选择题。模型读取几何图、题干和四个选项，用 `\boxed{A}` 这样的格式给出答案。训练后，用同一份测试集评测基座模型和 checkpoint。

## 1. 安装依赖

使用[共用 uv CUDA 项目](../../../local/README.md#安装)。以下命令均从仓库根目录执行。

## 2. 下载并拆分 GeoQA

```bash
uv run --project local python experiments/vision-grpo/download-dataset.py
```

脚本从 `hz2475/geoQA` 下载数据。训练集写入 `experiments/vision-grpo/datasets/train.parquet`，原章记录为 3,503 条。脚本用种子 42 打乱原测试划分，取末尾 100 条写入同目录的 `test.parquet`。

需要锁定数据版本时，给下载命令传入 `--revision`。

## 3. 查看可用参数

```bash
uv run --project local python experiments/vision-grpo/download-dataset.py --help
uv run --project local python experiments/vision-grpo/local/train_torch.py --help
uv run --project local python experiments/vision-grpo/local/train_verl.py --help
uv run --project local python experiments/vision-grpo/local/eval_torch.py --help
uv run --project local python experiments/vision-grpo/analysis.py --help
```

## 4. 可选：运行 1-step 验证

用 PyTorch 对一道题采样 4 条回答，每条最多生成 256 个 token。终端会打印回答样本。若 4 条回答得分相同，脚本跳过该组，日志中的 `train_datums` 为 0，不更新参数。训练输出目录已存在时会报错退出；重跑请用 `--output-dir` 指定新目录。

```bash
uv run --project local python experiments/vision-grpo/local/train_torch.py \
  --steps 1 --batch-size 1 --group-size 4 --max-tokens 256 \
  --save-every 0 --no-save-weights --show-samples --loss-reduction sum \
  --swanlab-mode disabled --output-dir outputs/vision-grpo-smoke
```

`--no-save-weights` 关闭中间和最终权重保存。第 8 步不使用这次验证的产物。

## 5. 可选：启动 20-step 小规模训练

每步取 8 道题，每题采样 8 条回答。GRPO 用回答奖励减去同题平均分作为优势。损失只计回答位置。两个后端都要求 `--loss-reduction`。这里用 `sum` 对参与训练的 token 损失求和。`token_mean` 还会除以这些 token 的数量。

第 5、6 步都在线记录到 SwanLab 的 `agentic-rl-lab-vision-grpo` 项目。在第一次启动这两档中的任一训练前登录一次：

```bash
uv run --project local swanlab login
```

选择下列一个后端。两个示例都每 10 步保存一次。训练输出目录已存在时会报错退出；重跑请用 `--output-dir` 指定新目录。

### 5.1 用 PyTorch 训练

```bash
uv run --project local python experiments/vision-grpo/local/train_torch.py \
  --steps 20 --batch-size 8 --group-size 8 --max-tokens 1024 \
  --learning-rate 4e-5 \
  --save-every 10 --loss-reduction sum \
  --experiment-name vision-grpo-qwen35-4b-geoqa-torch-20 --swanlab-mode online \
  --output-dir outputs/vision-grpo-torch-20
```

第 20 步适配器位于 `outputs/vision-grpo-torch-20/step-20/`。

### 5.2 用 verl 训练

```bash
uv run --project local torchrun --standalone --nproc_per_node=1 \
  experiments/vision-grpo/local/train_verl.py \
  --steps 20 --batch-size 8 --group-size 8 --max-tokens 1024 \
  --learning-rate 4e-5 \
  --save-every 10 --loss-reduction sum \
  --experiment-name vision-grpo-qwen35-4b-geoqa-verl-20 --swanlab-mode online \
  --output-dir outputs/vision-grpo-verl-20
```

第 20 步适配器位于 `outputs/vision-grpo-verl-20/global_step_20/actor/adapter/`。

## 6. 启动 100-step 正式训练

正式训练从头开始，不接第 5 步的权重。每 25 步保存一次。若跳过了第 5 步，先执行其中的 SwanLab 登录命令。训练输出目录已存在时会报错退出；重跑请用 `--output-dir` 指定新目录。

### 6.1 用 PyTorch 训练

```bash
uv run --project local python experiments/vision-grpo/local/train_torch.py \
  --base-model Qwen/Qwen3.5-4B --lora-rank 32 \
  --steps 100 --batch-size 8 --group-size 8 --max-tokens 1024 \
  --temperature 1.0 --top-p 1.0 --learning-rate 4e-5 \
  --save-every 25 --loss-reduction sum \
  --experiment-name vision-grpo-qwen35-4b-geoqa-torch-100 --swanlab-mode online \
  --output-dir outputs/vision-grpo-torch-100
```

第 100 步适配器位于 `outputs/vision-grpo-torch-100/step-100/`。

### 6.2 用 verl 训练

```bash
uv run --project local torchrun --standalone --nproc_per_node=1 \
  experiments/vision-grpo/local/train_verl.py \
  --base-model Qwen/Qwen3.5-4B --lora-rank 32 \
  --steps 100 --batch-size 8 --group-size 8 --max-tokens 1024 \
  --temperature 1.0 --top-p 1.0 --learning-rate 4e-5 \
  --save-every 25 --loss-reduction sum \
  --experiment-name vision-grpo-qwen35-4b-geoqa-verl-100 --swanlab-mode online \
  --output-dir outputs/vision-grpo-verl-100
```

第 100 步适配器位于 `outputs/vision-grpo-verl-100/global_step_100/actor/adapter/`。两个后端都按 `--output-dir` 和步数命名保存目录，不使用 `--weights-name` 指定本地路径。

## 7. 评测基座模型

评测使用准备好的 100 道测试题，贪心生成，每条回答最多 1,024 个 token。评测不写 SwanLab。若训练时用 `--revision` 固定了模型版本，评测基座和 checkpoint 时传入同一版本。

每次评测一个模型，并为基座与 checkpoint 使用不同输出文件。

```bash
uv run --project local python experiments/vision-grpo/local/eval_torch.py \
  --base-model Qwen/Qwen3.5-4B --max-tokens 1024 --limit 100 \
  --output outputs/vision-grpo-eval/run-1/base.json
```

## 8. 评测 checkpoint

选择与训练后端和步数对应的 checkpoint。

### 8.1 PyTorch 第 20 步

```bash
uv run --project local python experiments/vision-grpo/local/eval_torch.py \
  --base-model Qwen/Qwen3.5-4B --model-path outputs/vision-grpo-torch-20/step-20 \
  --max-tokens 1024 --limit 100 --output outputs/vision-grpo-eval/run-1/torch-step-20.json
```

### 8.2 verl 第 20 步

```bash
uv run --project local python experiments/vision-grpo/local/eval_torch.py \
  --base-model Qwen/Qwen3.5-4B --model-path outputs/vision-grpo-verl-20/global_step_20/actor/adapter \
  --max-tokens 1024 --limit 100 --output outputs/vision-grpo-eval/run-1/verl-step-20.json
```

### 8.3 PyTorch 第 100 步

```bash
uv run --project local python experiments/vision-grpo/local/eval_torch.py \
  --base-model Qwen/Qwen3.5-4B --model-path outputs/vision-grpo-torch-100/step-100 \
  --max-tokens 1024 --limit 100 --output outputs/vision-grpo-eval/run-1/torch-step-100.json
```

### 8.4 verl 第 100 步

```bash
uv run --project local python experiments/vision-grpo/local/eval_torch.py \
  --base-model Qwen/Qwen3.5-4B --model-path outputs/vision-grpo-verl-100/global_step_100/actor/adapter \
  --max-tokens 1024 --limit 100 --output outputs/vision-grpo-eval/run-1/verl-step-100.json
```

对照各 JSON 中的 `metrics.accuracy` 和 `metrics.format_rate`。前者是答对的比例，后者是能解析出选项的比例。

## 9. 附录：本章文件

| 文件 | 作用 |
| --- | --- |
| [task.py](task.py) | 采样图文回答并构造训练样本 |
| [train_torch.py](train_torch.py) / [train_verl.py](train_verl.py) | 运行训练并保存结果 |
| [eval_torch.py](eval_torch.py) | 评测 GeoQA 选择题并写入 JSON |
| [analysis.py](../analysis.py) | 绘制原章内置的对照数据，不读取本次评测 JSON |
