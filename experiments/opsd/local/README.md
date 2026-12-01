# OPSD 快速启动

学生只看题目并生成回答。教师用同一基座关闭学生的 LoRA，结合参考解答给同一份回答打分。教师不需要再加载一份模型权重。

按[本地 CUDA 环境](../../../local/README.md)准备环境，从仓库根目录执行下列命令。

## 1. 下载数据

```bash
uv run --project local python experiments/opsd/00-datasets.py
```

脚本将固定 revision 的两份数据写入 `experiments/opsd/datasets/`：`siyanzhao/Openthoughts_math_30k_opsd` 的 29,434 对题解，以及 `yentinglin/aime_2025` 的 30 道题。只需要其中一份时，用 `--only opsd` 或 `--only aime25`。

## 2. 启动训练

训练 100 步，每步 32 道题，每题采样 1 条回答，每条最多 1024 token。不截取训练子集。每 25 步保存 checkpoint。学生和教师共用 `Qwen/Qwen3.5-4B`，只训练学生的 LoRA，不更新输出层。训练用 importance sampling，学生每步使用最新权重采样。`--max-concurrency 32` 限制进行中的采样或教师打分请求数，不等于 GPU 的生成批大小。

### 2.1 正式训练

两条训练命令均在线记录。先登录 SwanLab，再选一个后端。每次运行都需要尚不存在的输出目录。

```bash
uv run --project local swanlab login
```

```bash
uv run --project local bash experiments/opsd/local/run_torch.sh \
  --mode async --base-model Qwen/Qwen3.5-4B --lora-rank 64 --no-train-unembed \
  --steps 100 --batch-size 32 --group-size 1 --max-tokens 1024 --sample-size 0 \
  --max-concurrency 32 --temperature 1.1 --top-p 0.95 --top-k 20 \
  --no-student-thinking --no-teacher-thinking --sampler-refresh-steps 1 \
  --kl-penalty-coef 1.0 --learning-rate 5e-6 --save-every-steps 25 --swanlab-mode online

NPROC_PER_NODE=1 uv run --project local bash experiments/opsd/local/run_verl.sh \
  --mode async --base-model Qwen/Qwen3.5-4B --lora-rank 64 --no-train-unembed \
  --steps 100 --batch-size 32 --group-size 1 --max-tokens 1024 --sample-size 0 \
  --max-concurrency 32 --temperature 1.1 --top-p 0.95 --top-k 20 \
  --no-student-thinking --no-teacher-thinking --sampler-refresh-steps 1 \
  --kl-penalty-coef 1.0 --learning-rate 5e-6 --save-every-steps 25 --swanlab-mode online
```

checkpoint 日志分别记录 `checkpoint/state_path` 和 `checkpoint/sampler_weights_path`。PyTorch 的最终适配器在 `outputs/opsd-torch/step000100`。verl 的最终 checkpoint 在 `outputs/opsd-verl/step000100`，评测使用其中的 `adapter/`。

同步采样时，在启动脚本尾部传入 `--mode sync`，且不要传 `--max-concurrency`。

### 2.2 可选：短测

在所选后端的命令中改用 `--steps 10 --batch-size 4 --sample-size 100 --save-every-steps 1 --swanlab-mode disabled`，并加上 `--output-dir outputs/opsd-torch-smoke` 或 `--output-dir outputs/opsd-verl-smoke`。

## 3. 运行评测

### 3.1 评测基座

每题生成 12 条回答，每条最多 38912 token。三个评测命令使用相同的温度和思考模式。基座评测应使用与训练相同的模型版本或本地快照。

```bash
uv run --project local python experiments/opsd/local/eval_torch.py \
  --base-model Qwen/Qwen3.5-4B --val-n 12 --max-tokens 38912 --temperature 1.0 \
  --enable-thinking false --output outputs/opsd-eval/aime25-base.jsonl
```

### 3.2 评测 OPSD checkpoint

选择对应后端的命令。若更换了训练输出目录，请使用 `checkpoint/sampler_weights_path` 的实际值，并为这次训练指定独立的结果目录。后续补评和绘图使用同一结果目录。

```bash
uv run --project local python experiments/opsd/local/eval_torch.py \
  --model-path outputs/opsd-torch/step000100 \
  --val-n 12 --max-tokens 38912 --temperature 1.0 --enable-thinking false \
  --output outputs/opsd-eval/torch/aime25-sampler-steps100.jsonl

uv run --project local python experiments/opsd/local/eval_torch.py \
  --model-path outputs/opsd-verl/step000100/adapter \
  --val-n 12 --max-tokens 38912 --temperature 1.0 --enable-thinking false \
  --output outputs/opsd-eval/verl/aime25-sampler-steps100.jsonl
```

脚本报告 Average@N、Pass@N 和 boxed format rate。AIME 答案均为整数，使用整数精确匹配。

### 3.3 补评中间 checkpoint

用相同参数补评第 25、50、75 步。评测 verl 时，将 `BACKEND` 改为 `verl`：

```bash
BACKEND=torch
TRAIN_DIR="outputs/opsd-$BACKEND"
RESULT_DIR="outputs/opsd-eval/$BACKEND"
for step in 25 50 75; do
  printf -v checkpoint '%s/step%06d' "$TRAIN_DIR" "$step"
  if [[ "$BACKEND" == verl ]]; then checkpoint="$checkpoint/adapter"; fi
  uv run --project local python experiments/opsd/local/eval_torch.py \
    --model-path "$checkpoint" --val-n 12 --max-tokens 38912 --temperature 1.0 \
    --enable-thinking false --output "$RESULT_DIR/aime25-sampler-steps$step.jsonl"
done
```

### 3.4 绘制 checkpoint 对比图

完成基座和四个 checkpoint 的评测后，读取对应后端的结果目录绘图：

```bash
RESULT_DIR=outputs/opsd-eval/torch
ln -s "$PWD/outputs/opsd-eval/aime25-base.jsonl" "$RESULT_DIR/aime25-base.jsonl"
uv run --project local python experiments/opsd/analysis.py \
  --result-dir "$RESULT_DIR" --output "$RESULT_DIR/aime25-opsd-progress.png"
```

[原实验对比图](../images/aime25-opsd-progress.png)使用原实验的基座及四个 checkpoint 结果。
