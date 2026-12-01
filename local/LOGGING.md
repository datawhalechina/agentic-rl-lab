# 训练日志与保存产物

训练指标打印到终端。启用 SwanLab 后，也可在看板查看。GRPO 和 GSPO 分别在各自的 `local/metrics.py` 定义指标键，两个后端复用本章的定义。例如，GRPO 记录 `datums`、`reward` 和 `frac_degenerate`，GSPO 使用 `train/datums` 及细分的奖励指标。下文以 GRPO 为例，其他章节见各自的 `local/README.md`。

## 常用日志键

| 指标 | 产生位置 | 含义 |
| --- | --- | --- |
| `datums` / `train_tokens` | grpo 的 `local/metrics.py` 的 `rollout_metrics`，verl 侧经 `local/verl_logging.py` 调用 | 分别统计优势非零的回答数和这些回答的 token 数。GSPO 的 `rollout_metrics` 用 `train/datums` 统计非退化组的回答数，其 `gspo/train_tokens` 由 `loss_metrics` 输出。 |
| `train/update_skipped` | verl：`local/verl_logging.py`；Torch：DAPO、GRPO、GSPO、ReTool、Search-R1 的 `train_torch.py` | 本轮没有更新时为 1。 |
| `train/optimizer_updates` | grpo、gspo 的 `train_torch.py` | 从启动起已经执行的优化器更新次数。 |
| `train/data_cursor_consumed` | grpo、gspo 的 `local/metrics.py`，verl 侧由 `local/verl_logging.py` 传入 | 已经从数据集取走的题目数（含重复取用）。 |

## GRPO 的奖励、长度与损失指标

默认项目名 `agentic-rl-lab-grpo`，`--source-script 03-grpo.py` 时用 `agentic-rl-lab-grpo-tashan`。

| 指标 | 产生位置 | 含义 |
| --- | --- | --- |
| `reward` | `grpo/local/metrics.py` | 对每题组内奖励取平均，再对本轮各题取平均。 |
| `frac_degenerate` | `grpo/local/metrics.py` | 本轮组内所有回答奖励相同的题目比例。 |
| `rollout/avg_gen_len` | `grpo/local/metrics.py` | 所有回答的平均 token 数。 |
| `torch/loss` | `train_torch.main` | 本轮各微批损失之和，量纲依赖 `--reduction`，见下文「GRPO 损失的归约与展示口径」。 |
| `torch/backward_calls` | `train_torch.update_policy` | 本轮调用了多少次 `loss.backward()`，等于微批个数。 |
| `cispo/*` | `metrics.loss_metrics` | CISPO 有训练 token 时写出，见下文「GRPO 损失的归约与展示口径」。 |
| `loss_mean` | `metrics.loss_metrics` | CISPO 的展示指标，不参与反向传播。 |

`tutorial/step` 从 0 开始。

## 从日志确认 GRPO 是否更新参数

| 后端 | 跳过 | 更新 |
| --- | --- | --- |
| Torch | `train/optimizer_updates` 不增长，`datums` 为 0，`frac_degenerate` 为 1 | `train/optimizer_updates` 加 1，`datums` 等于优势非零的回答数 |
| verl | `tutorial/skipped_zero_signal` 和 `train/update_skipped` 都为 1，`datums` 为 0 | 两个跳过标记都为 0，`datums` 为本轮参与损失计算的回答数 |

## GRPO 损失的归约与展示口径

`torch/loss` 记录本轮各微批损失之和。`sum` 累加回答 token 的损失。`token_mean` 用相同的和除以整轮参与训练的回答 token 数。比较曲线时保持归约方式一致，不把训练损失与下述展示指标混用。

`loss_mean` 沿用 `experiments/grpo/03-grpo.py` 的展示口径。对每条优势非零的回答，先计算「提示词 token 数减 1，再加回答 token 数」，再将这些长度相加作为分母。提示词部分只计长度，不贡献损失。CISPO 反向传播使用回答 token 的损失之和，不除以这个分母。`cispo/train_tokens` 只统计参与训练的回答 token。

## GRPO 保存哪些文件

Torch 训练结束时写出 `final/`。默认 `--save-every 0`，不写中间的 `step-N/`。将 `--save-every` 设为正整数后，每到保存轮次就写一个 `step-N/`。最后一轮若也命中保存间隔，会同时写出 `step-N/` 和 `final/`，两处 LoRA 权重相同。

这两个目录都包含 PEFT 适配器、tokenizer 和 `training_state.pt`。状态文件记录优化器、Torch 随机数状态和训练计数。GRPO 的 Torch 入口不读取这份状态续训。Spec-o3 的 `--resume-optimizer` 恢复优化器和 Torch 随机数状态，RL 轮次重新计数。Tournament-GRPO 的 `--resume` 还会恢复已完成轮次。

verl 使用原生 checkpoint 目录，不使用 Torch 的 `final/` 和 `step-N/` 命名。GRPO 默认每 10 轮保存，checkpoint 位于 `outputs/grpo-verl/global_step_<N>/`。
