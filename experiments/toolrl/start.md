# ToolRL 快速启动

以下命令均从仓库根目录运行。项目要求 Python `>=3.13`。

```bash
uv sync
trio login
swanlab login
```

## 1. 下载数据

```bash
uv run python experiments/toolrl/prepare_data.py
```

脚本从官方仓库 [qiancheng0/ToolRL](https://github.com/qiancheng0/ToolRL) 下载 `dataset/rlla_4k_raw/rlla_rl.json`（约 15 MB，4000 条），用固定 seed 打乱后留出 2% 作为 test，写入：

```text
experiments/toolrl/datasets/train.jsonl   3920 条
experiments/toolrl/datasets/test.jsonl      80 条
```

训练时不执行任何工具，因此不需要沙箱、搜索后端或额外的 API Key。

## 2. 评测 Base Model

```bash
uv run python experiments/toolrl/eval.py \
    --output experiments/toolrl/eval-results/base.jsonl
```

默认使用贪心解码（`--temperature 0`），每题 1 条。逐条结果写入 `base.jsonl`，汇总指标写入 `base.summary.json`。

汇总同时给出两组指标：`all` 是全部 80 条；`clean` 去掉了 [`test_exclude.json`](./test_exclude.json) 中 8 条标准答案有误的样本（例如整数被写成 `"765.0"`、嵌套 JSON 被截断）。修改排除列表后，可以不重新采样，直接重新汇总：

```bash
uv run python experiments/toolrl/eval.py --summarize-only \
    --output experiments/toolrl/eval-results/base.jsonl
```

重新汇总只更新统计结果，沿用采样时的模型、权重、采样条数、温度和格式选项。新版逐条结果的 `eval_config` 保存这些设置。旧版 JSONL 请和对应的 `.summary.json` 放在一起。如果只有旧版 JSONL，脚本会从回答数量推断 `n`，其余无法恢复的设置显示为 `null`。

## 3. 启动训练

先跑 2 步冒烟，确认 prompt、奖励和远端训练都正常：

```bash
uv run python experiments/toolrl/train.py \
    --max-steps 2 \
    --questions-per-batch 4 \
    --group-size 4 \
    --save-every 0 \
    --swanlab-mode disabled
```

第 0 步会打印 prompt 末尾和第一条采样。prompt 应以 `<|im_start|>assistant\n` 结尾，采样应由模型自己写出 `<think>` 开头。

20 步验证训练：

```bash
uv run python experiments/toolrl/train.py \
    --max-steps 20 \
    --questions-per-batch 32 \
    --group-size 4 \
    --save-every 10 \
    --run-name toolrl-qwen35-4b-step20 \
    --save-rollouts \
    --swanlab-mode online
```

加 `--save-rollouts` 会把每步全部采样（文本、奖励分项、advantage）写入 `experiments/toolrl/rollouts/<run-name>.jsonl`，方便逐条查看模型行为的变化。

每 `--save-every` 步保存一次 checkpoint；若最后一步不在保存间隔上，结束时再保存一次 `-final`。终端会打印 sampler weights 的 `trio://` 路径，评测时需要用到。

默认超参：Qwen3.5-4B，LoRA rank 32，lr `4e-5`，每题 4 条采样，prompt 上限 2048 tokens，生成上限 1024 tokens，PyTRIO 内置 `ppo` loss（clip ε=0.2），不加 KL。

prompt 与官方一致，以 `<|im_start|>assistant\n` 结尾，`<think>` 由模型自己写出（Qwen3.5 的模板在关闭 thinking 时会插入一个空思考块，脚本会把它删掉）。加 `--think-prefill` 可改为在 prompt 末尾预填 `<think>\n`，见第 6 节。

格式检查前默认把 `</think>` 后的双换行归一成单换行，以适配 Qwen3.5 的输出习惯。加 `--strict-think-newline` 可关闭归一化，与官方格式检查完全一致。

## 4. 评测训练后的权重

```bash
uv run python experiments/toolrl/eval.py \
    --model-path 'trio://RUN_ID/sampler_weights/toolrl-qwen35-4b-step20-step-20-weights' \
    --output experiments/toolrl/eval-results/step20.jsonl
```

Base 与 checkpoint 必须使用相同的评测参数（`--temperature`、`--n`、`--max-tokens`、`--strict-think-newline`、`--think-prefill`）。

## 5. BFCL 评测

在 BFCL v4 的 Non-Live 子集上测跨分布泛化，共 1240 题：

| 类别 | 题数 | 考察什么 |
| --- | ---: | --- |
| `simple_python` | 400 | 单个函数，调用一次 |
| `multiple` | 200 | 从多个候选函数里选对一个 |
| `parallel` | 200 | 同一函数调用多次 |
| `parallel_multiple` | 200 | 多个函数各调用一次或多次 |
| `irrelevance` | 240 | 没有合适的函数，不应调用任何工具 |

先下载数据（约 1.5 MB，固定到 gorilla 仓库的 commit `f7cf7359b7`，写入 `experiments/toolrl/datasets/bfcl/`）：

```bash
uv run python experiments/toolrl/bfcl_eval.py --prepare
```

评测 Base Model：

```bash
uv run python experiments/toolrl/bfcl_eval.py \
    --output experiments/toolrl/eval-results/bfcl-base.jsonl
```

评测训练后的权重：

```bash
uv run python experiments/toolrl/bfcl_eval.py \
    --model-path 'trio://RUN_ID/sampler_weights/toolrl-qwen35-4b-step20-step-20-weights' \
    --output experiments/toolrl/eval-results/bfcl-step20.jsonl
```

想先快速检查，可以加 `--limit 5` 每类只跑 5 题；加 `--categories irrelevance` 等只跑指定类别。汇总写入同名的 `.summary.json`，包括各类别准确率和四个 AST 类别的平均分。

说明：

- prompt 沿用 ToolRL 官方 BFCL handler（`benchmarks/BFCL/rlla_qwen.py`）的模板；解析同样只取**最后一个** `<tool_call>` 块，所以把多个调用拆成多个块的模型在 parallel 类别上会被判错。
- 打分用 [`bfcl_checker.py`](./bfcl_checker.py)，它是 BFCL 官方 AST checker 的 Python 精简移植版。结果不是官方排行榜流程跑出来的，不能直接与论文或排行榜的数字比较。

## 6. 消融实验（可选）

奖励粒度与尺度消融对应论文的实验，其余参数与第 3 步保持一致：

```bash
# 奖励粒度：fine（默认）/ intermediate / coarse / strict
--granularity coarse

# 正确性奖励缩放到 [-1, 1]（论文 Equal Max）
--correct-max 1.0

# advantage 只减组内均值，不除标准差
--no-std-norm
```

每组消融请使用不同的 `--run-name`，方便在 SwanLab 中对比。

### `<think>` 预填消融

默认 prompt 以 `<|im_start|>assistant\n` 结尾，`<think>` 由模型自己写出，与官方一致。加 `--think-prefill` 后改为开启 thinking 渲染，prompt 以 `<think>\n` 结尾，模型直接续写思考内容，格式奖励里"写出 `<think>`"这一项因此被免掉。

prompt 不同，训练和所有评测（包括 Base）都要加同一个开关：

```bash
uv run python experiments/toolrl/train.py \
    --max-steps 20 \
    --questions-per-batch 32 \
    --group-size 4 \
    --save-every 10 \
    --run-name toolrl-qwen35-4b-step20-prefill \
    --think-prefill \
    --swanlab-mode online

uv run python experiments/toolrl/eval.py --think-prefill \
    --output experiments/toolrl/eval-results/prefill-base.jsonl

uv run python experiments/toolrl/bfcl_eval.py --think-prefill \
    --output experiments/toolrl/eval-results/bfcl-prefill-base.jsonl
```

评测 checkpoint 时同样加 `--think-prefill`，再用 `--model-path` 指定权重。汇总文件中的 `think_prefill` 字段记录了评测时用的是哪种 prompt。
