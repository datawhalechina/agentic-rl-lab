# Medical OPD：本地医疗监督训练与蒸馏

先训练医疗 SFT 教师。SAR-OPD 先向这位教师蒸馏，再用基座教师在 C-Eval 训练集上继续训练。IDT-OPD 从新学生开始，交替使用两位教师。

核心机制与实验过程见[原章详细讲解](../readme.md)。OPD 让学生生成回答，再让教师对同一条回答的每个 token 计算 logprob。训练信号为教师 logprob 减去学生采样时的 logprob，再乘 `kl_penalty_coef`，并停止对该信号求导。学生用 IS 或 PPO 目标更新，只计算回答 token 的损失。SAR-OPD 分阶段切换教师，IDT-OPD 按 step 交替切换教师，两者都让教师评价学生实际采样的轨迹。

按[本地 CUDA 环境](../../../local/README.md)安装依赖，从仓库根目录执行。选定 PyTorch 或 verl 后，沿用对应的产物路径。每次训练都需要尚不存在的输出目录。

Medical OPD 和 IDT 的命令把学生放在 `cuda:0`，把医疗教师放在 `cuda:1`。verl 示例使用单进程。这两个阶段需要第二张可见 GPU 及上一阶段生成的真实医疗教师适配器。学生与教师的词表必须一致。SAR-OPD 的 C-Eval 阶段关闭学生适配器，用同一基座给学生回答打分。

## 1. 下载数据

```bash
uv run --project local python experiments/medical-opd/00-download-dataset.py
```

脚本将 `FreedomIntelligence/medical-o1-reasoning-SFT` 中文训练集、`bigbio/med_qa` 中文四选一测试样本和 `ceval/ceval-exam` 的 8 个非医疗科目写入 `experiments/medical-opd/datasets/`。医疗 SFT 和医疗 OPD 都读 `medical-o1-reasoning-SFT-zh/train.jsonl`，后者只用题目。C-Eval 训练读 `ceval-non-med/opd_train.jsonl`，不使用答案。MedQA-zh 和 C-Eval 各自的 `test_sample.jsonl` 只用于评测。

### 1.1 可选：检查数据准备

将试跑数据写到单独的目录，避免覆盖正式数据。医疗 SFT 仍下载全量数据，另导出 100 条训练样本。

```bash
uv run --project local python experiments/medical-opd/00-download-dataset.py \
  --data-dir outputs/medical-opd-data-smoke --medical-sft-sample-size 100 \
  --medqa-sample-size 20 --ceval-train-size 100 --ceval-test-size 20
```

若只准备了这份数据，在 SFT 试跑命令中加上 `--dataset-path outputs/medical-opd-data-smoke/medical-o1-reasoning-SFT-zh/train_sample.jsonl`。正式训练和评测仍使用上一步的正式数据。

## 2. 启动训练

`run_torch.sh` 和 `run_verl.sh` 默认传入 `--loss-reduction sum`，按整次更新的 token 目标求和，不除以 token 数。可在命令末尾用 `--loss-reduction token_mean` 覆盖：SFT 除以受监督 token 数，OPD 除以 completion token 数。microbatch 拆分不改变整次更新的分母。

SFT 的 `train/loss` 始终是受监督 token 的平均交叉熵，不随归约选项改变口径。OPD 的 `torch/` 或 `verl/` 日志中，`objective_sum` 是整次更新的目标之和，`completion_token_mean` 是该和除以 completion token 数，`optimizer_loss` 是按所选归约得到的优化目标。IDT-OPD 为这些字段加上 `medical/` 或 `ceval/` 前缀，其 `medical/loss`、`ceval/loss` 固定记录本地 `objective_sum`，不随归约选项改变口径。

### 2.1 训练医疗 SFT 教师

SFT 只对助手回复计算损失。正式训练用全量医疗数据，训练 3 轮，每批 16 条。单条样本的提示和回答合计最多 2048 token。每 1000 步及每个轮次结束时保存。

#### 2.1.1 可选：小成本试跑 SFT

选一个后端，训练 100 条样本、1 轮、每批 2 条，禁用 SwanLab。不要把试跑适配器当作后续蒸馏的正式教师。

```bash
uv run --project local bash experiments/medical-opd/local/run_torch.sh sft \
  --sample-size 100 --num-epochs 1 --batch-size 2 --max-length 2048 \
  --swanlab-mode disabled --output-dir outputs/medical-sft-torch-smoke

NPROC_PER_NODE=1 uv run --project local bash experiments/medical-opd/local/run_verl.sh sft \
  --sample-size 100 --num-epochs 1 --batch-size 2 --max-length 2048 \
  --swanlab-mode disabled --output-dir outputs/medical-sft-verl-smoke
```

#### 2.1.2 正式训练

以下正式 SFT 和三个 OPD 阶段都在线记录。先登录 SwanLab：

```bash
uv run --project local swanlab login
```

```bash
uv run --project local bash experiments/medical-opd/local/run_torch.sh sft \
  --num-epochs 3 --batch-size 16 --max-length 2048 --swanlab-mode online

NPROC_PER_NODE=1 uv run --project local bash experiments/medical-opd/local/run_verl.sh sft \
  --num-epochs 3 --batch-size 16 --max-length 2048 --swanlab-mode online
```

PyTorch 的正式教师适配器在 `outputs/medical-sft-torch/epoch003`。verl 的适配器在 `outputs/medical-sft-verl/epoch003/adapter`。用 `save/epoch003_weights_path` 日志字段中的值填写下一阶段的 `SFT_ADAPTER`，不要填 `trio://` 路径。

### 2.2 训练医疗 OPD 学生

从 `Qwen/Qwen3.5-4B` 新建学生。医疗 SFT 教师为学生回答打分。训练 300 步，每步 4 道题，每题 4 条回答，每条最多 2048 token，不截取训练子集。使用 PPO，每步刷新采样权重，第 300 步保存。

```bash
SFT_ADAPTER=outputs/medical-sft-torch/epoch003 TEACHER_DEVICE=cuda:1 \
  uv run --project local bash experiments/medical-opd/local/run_torch.sh medical \
  --mode async \
  --steps 300 --batch-size 4 --group-size 4 --sample-size 0 --max-tokens 2048 \
  --learning-rate 4e-5 --save-every-steps 300 --swanlab-mode online

SFT_ADAPTER=outputs/medical-sft-verl/epoch003/adapter NPROC_PER_NODE=1 TEACHER_DEVICE=cuda:1 \
  uv run --project local bash experiments/medical-opd/local/run_verl.sh medical \
  --mode async \
  --steps 300 --batch-size 4 --group-size 4 --sample-size 0 --max-tokens 2048 \
  --learning-rate 4e-5 --save-every-steps 300 --swanlab-mode online
```

最终 checkpoint 分别在 `outputs/medical-opd-torch/step000300` 和 `outputs/medical-opd-verl/step000300`。用 `save/step000300_weights_path` 日志字段确认评测路径。PyTorch 的 checkpoint 目录可直接用于评测。verl 使用其中的 `adapter/` 评测。

### 2.3 SAR-OPD：用 C-Eval 继续训练

将 `STUDENT_STATE` 设为医疗 OPD checkpoint 目录。verl 不用在这里加 `/adapter`。本地入口只接续学生权重，重新初始化优化器，并在首次更新前将初始 checkpoint 保存为 `source-copy`。下面的命令用同一基座关闭学生适配器来打分。如果学生使用本地快照，请把 `--teacher-base-model` 改为同一路径，以免加载另一份教师。

```bash
STUDENT_STATE=outputs/medical-opd-torch/step000300 \
  uv run --project local bash experiments/medical-opd/local/run_torch.sh ceval \
  --steps 300 --batch-size 4 --group-size 4 --sample-size 0 --max-tokens 2048 \
  --learning-rate 5e-6 --save-every-steps 50 --swanlab-mode online

STUDENT_STATE=outputs/medical-opd-verl/step000300 NPROC_PER_NODE=1 \
  uv run --project local bash experiments/medical-opd/local/run_verl.sh ceval \
  --steps 300 --batch-size 4 --group-size 4 --sample-size 0 --max-tokens 2048 \
  --learning-rate 5e-6 --save-every-steps 50 --swanlab-mode online
```

最终适配器分别在 `outputs/medical-ceval-torch/step000300` 和 `outputs/medical-ceval-verl/step000300/adapter`。见[原实验 SAR-OPD 结果图](../images/sar_opd_analysis.png)。

### 2.4 IDT-OPD：交替使用两位教师

该方案不接续医疗 OPD 的学生。它从基座新建学生，先做一步医疗任务，再做一步 C-Eval。医疗任务使用 SFT 教师，C-Eval 使用基座教师。共训练 600 步，每项任务各 300 步。

```bash
SFT_ADAPTER=outputs/medical-sft-torch/epoch003 TEACHER_DEVICE=cuda:1 \
  uv run --project local bash experiments/medical-opd/local/run_torch.sh multi \
  --medical-sample-size 0 --ceval-sample-size 0 \
  --steps 600 --medical-steps-per-cycle 1 --ceval-steps-per-cycle 1 \
  --batch-size 4 --group-size 4 --max-tokens 2048 \
  --learning-rate 1e-5 --save-every-steps 50 --swanlab-mode online

SFT_ADAPTER=outputs/medical-sft-verl/epoch003/adapter NPROC_PER_NODE=1 TEACHER_DEVICE=cuda:1 \
  uv run --project local bash experiments/medical-opd/local/run_verl.sh multi \
  --medical-sample-size 0 --ceval-sample-size 0 \
  --steps 600 --medical-steps-per-cycle 1 --ceval-steps-per-cycle 1 \
  --batch-size 4 --group-size 4 --max-tokens 2048 \
  --learning-rate 1e-5 --save-every-steps 50 --swanlab-mode online
```

最终适配器分别在 `outputs/medical-multi-torch/step000600` 和 `outputs/medical-multi-verl/step000600/adapter`。两种后端都保存初始 checkpoint，此后每 50 步保存一次。[原实验 IDT-OPD 结果图](../images/idt_opd_analysis.png)对比了第 100 步和第 200 步。要运行原章的 2:1 配置，将 `--medical-steps-per-cycle` 改为 2、`--save-every-steps` 改为 60，并为该次运行另设 `--output-dir`。

### 2.5 可选：试跑三个蒸馏阶段

从同一后端的 SFT 短测接续。将正式命令中的 `SFT_ADAPTER` 改为 `outputs/medical-sft-torch-smoke/epoch001` 或 `outputs/medical-sft-verl-smoke/epoch001/adapter`。三个阶段都改为 `--steps 10 --batch-size 2 --group-size 2 --swanlab-mode disabled`。保留各阶段的学习率和生成预算。

- Medical OPD：改用 `--sample-size 100 --save-every-steps 5`，另设输出目录，例如 `outputs/medical-opd-torch-smoke` 或 `outputs/medical-opd-verl-smoke`。
- SAR-OPD 的 C-Eval 阶段：将 `STUDENT_STATE` 设为上一个短测输出目录下的 `step000010`。改用 `--sample-size 100 --save-every-steps 5`，另设 C-Eval 短测输出目录。
- IDT-OPD：改用 `--medical-sample-size 100 --ceval-sample-size 100 --save-every-steps 10`，保留 1:1 调度并另设 IDT 短测输出目录。

如果只准备了第 1.1 节的数据，另加以下参数：

- Medical OPD：`--dataset-path outputs/medical-opd-data-smoke/medical-o1-reasoning-SFT-zh/train_sample.jsonl`
- SAR-OPD：`--dataset-path outputs/medical-opd-data-smoke/ceval-non-med/opd_train.jsonl`
- IDT-OPD：`--medical-dataset-path outputs/medical-opd-data-smoke/medical-o1-reasoning-SFT-zh/train_sample.jsonl --ceval-dataset-path outputs/medical-opd-data-smoke/ceval-non-med/opd_train.jsonl`

## 3. 运行评测

MedQA-zh 最多评测 600 题，每题最多生成 1024 token。C-Eval non-med 最多评测 300 道保留题，每题最多生成 8192 token。两项评测的并发上限均为 16。比较时保持数据、提示词、温度和输出预算一致。

评测入口读取 MedQA-zh 和 C-Eval 测试集，在本地生成回答并评分。

### 3.1 评测基座

```bash
uv run --project local python experiments/medical-opd/local/eval_torch.py \
  --suite medical --model Qwen/Qwen3.5-4B --max-tokens 1024 --concurrency 16 \
  --output-path outputs/medical-opd-eval/medqa-base.jsonl
uv run --project local python experiments/medical-opd/local/eval_torch.py \
  --suite ceval --model Qwen/Qwen3.5-4B --max-tokens 8192 --concurrency 16 \
  --output-path outputs/medical-opd-eval/ceval-base.jsonl
```

使用本地快照或固定版本训练时，将 `--model` 和 `--revision` 设为训练所用的值。

### 3.2 评测训练后的模型

下面评测 Medical OPD 第 300 步的适配器。选择与训练一致的后端。评测 SFT、SAR-OPD 或 IDT-OPD 时，用对应阶段的 `save/..._weights_path` 日志值替换 `--adapter-path`，并给两项评测各设一个新文件名。

**PyTorch：**

```bash
uv run --project local python experiments/medical-opd/local/eval_torch.py \
  --suite medical --adapter-path outputs/medical-opd-torch/step000300 \
  --max-tokens 1024 --concurrency 16 --output-path outputs/medical-opd-eval/medqa-torch.jsonl
uv run --project local python experiments/medical-opd/local/eval_torch.py \
  --suite ceval --adapter-path outputs/medical-opd-torch/step000300 \
  --max-tokens 8192 --concurrency 16 --output-path outputs/medical-opd-eval/ceval-torch.jsonl
```

**verl：**

```bash
uv run --project local python experiments/medical-opd/local/eval_torch.py \
  --suite medical --adapter-path outputs/medical-opd-verl/step000300/adapter \
  --max-tokens 1024 --concurrency 16 --output-path outputs/medical-opd-eval/medqa-verl.jsonl
uv run --project local python experiments/medical-opd/local/eval_torch.py \
  --suite ceval --adapter-path outputs/medical-opd-verl/step000300/adapter \
  --max-tokens 8192 --concurrency 16 --output-path outputs/medical-opd-eval/ceval-verl.jsonl
```

脚本写出逐题 JSONL 和同名的 `.metrics.json`。每次评测使用不同的输出文件，以免覆盖。
