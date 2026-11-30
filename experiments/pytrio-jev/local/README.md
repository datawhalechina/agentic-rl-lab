# 启动命令

按[本地 CUDA 环境](../../../local/README.md)准备环境。以下命令从仓库根目录运行。

## 1. 下载与切分数据

准备 typed-decisions train、ToolACE 1200 条和五项评测集：

```bash
uv run --project local python experiments/pytrio-jev/00-prepare-data.py
```

## 2. 小规模训练

选择一个后端。下面用 64 条记录训练一轮。训练输出目录须尚不存在。

Torch：

```bash
uv run --project local bash experiments/pytrio-jev/local/run_torch.sh \
  --max-samples 64 --epochs 1 --save-every 0 --swanlab-mode offline \
  --output-dir outputs/pytrio-jev-torch-smoke
```

verl 使用单 rank，并通过共用项目的解释器启动：

```bash
export JEV_PYTHON="$(uv run --project local python -c 'import sys; print(sys.executable)')"
uv run --project local bash experiments/pytrio-jev/local/run_verl.sh \
  --max-samples 64 --epochs 1 --save-every 0 --swanlab-mode offline \
  --output-dir outputs/pytrio-jev-verl-smoke
```

## 3. 正式训练

约 2160 条 × 2 epoch ÷ 16 = 270 步。每 60 步保存一次，轮次结束时也会保存。
本地默认 LoRA 目标不含输出层，下面显式加入原训练使用的 `lm_head`。

```bash
uv run --project local swanlab login
TARGET_MODULES=q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj,gate_proj,up_proj,down_proj,lm_head
```

Torch：

```bash
uv run --project local bash experiments/pytrio-jev/local/run_torch.sh \
  --target-modules "$TARGET_MODULES" \
  --epochs 2 --batch-size 16 --save-every 60 --swanlab-mode online
```

verl：

```bash
export JEV_PYTHON="$(uv run --project local python -c 'import sys; print(sys.executable)')"
uv run --project local bash experiments/pytrio-jev/local/run_verl.sh \
  --target-modules "$TARGET_MODULES" \
  --epochs 2 --batch-size 16 --save-every 60 --swanlab-mode online
```

## 4. 内置样例推理

把 `ADAPTER` 设为训练得到的本地适配器目录。Torch 的路径为
`outputs/pytrio-jev-torch/pytrio-jev-qwen35-4b-step-270`。
verl 的路径为 `outputs/pytrio-jev-verl/pytrio-jev-qwen35-4b-step-270/adapter`。

```bash
ADAPTER='<本地 adapter 目录>'
uv run --project local python experiments/pytrio-jev/local/inference.py --weights "$ADAPTER"
```

省略 `--weights` 则评 base 模型。省略 `--input` 时运行内置样例。
推理读取 marker 前一位置的候选对数概率，只在候选符号间归一化。

## 5. 温度校准

在 calibration 划分上拟合 T，不用测试集拟合。分别校准基座与适配器：

```bash
uv run --project local python experiments/pytrio-jev/local/calibrate.py \
  --output experiments/pytrio-jev/outputs/calibration-base.json
uv run --project local python experiments/pytrio-jev/local/calibrate.py \
  --weights "$ADAPTER" --output experiments/pytrio-jev/outputs/calibration-checkpoint.json
```

校准文件记录模型版本和适配器摘要，评测时须使用对应模型的校准文件。

## 6. 五项基准评测

先校准，后读 test：

```bash
uv run --project local python experiments/pytrio-jev/local/eval_torch.py \
  --calibration experiments/pytrio-jev/outputs/calibration-base.json --tag base
uv run --project local python experiments/pytrio-jev/local/eval_torch.py \
  --weights "$ADAPTER" \
  --calibration experiments/pytrio-jev/outputs/calibration-checkpoint.json --tag step-270
```

评测将准确率、ECE 和 Brier 分数写入 `experiments/pytrio-jev/outputs/eval-<tag>.json`。
比较不同后端时，使用不同的 tag 保存报告。

## 7. 汇总对照参考基线

```bash
uv run --project local python experiments/pytrio-jev/analysis.py \
  experiments/pytrio-jev/outputs/eval-base.json \
  experiments/pytrio-jev/outputs/eval-step-270.json
```

汇总写入 `experiments/pytrio-jev/outputs/summary.md`。使用其他 tag 时修改报告路径。
