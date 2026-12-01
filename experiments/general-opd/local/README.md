# General OPD：在本地训练 DeepMath 学生模型

学生根据 DeepMath 题目生成回答。教师不给出新回答，只为学生生成的 token 打分。训练用两者的对数概率差更新学生的 LoRA 适配器。

按[本地 CUDA 环境](../../../local/README.md)安装依赖，从仓库根目录执行。每组命令在 PyTorch 和 verl 中二选一。重跑时使用尚不存在的输出目录。

学生是 `Qwen/Qwen3.5-4B`，教师是 `Qwen/Qwen3.8-27B`。下方命令让学生使用 `cuda:0`，教师使用 `cuda:1`，verl 启动单进程。请先确认第二张可见 GPU 能装下 27B 教师。已有同一教师的本地快照时，将 `--teacher-base-model` 的值替换为快照路径。两个模型的词表必须一致。

首次运行从 ModelScope 下载 DeepMath-103K 的第一个 parquet 分片，存到 `experiments/general-opd/datasets/DeepMath-103K/`。用 `--num-shards` 选择前几个分片。如果要同时启动两种后端，先让其中一个下载完共享分片，或为它们分别设置 `--dataset-dir`。

## 1. 运行同步版 demo

先按种子打乱数据，再用 `--sample-size 20` 选出最多 20 道题作为题目池。本步骤训练 1 步，`--batch-size 1` 只从题目池中取出 1 道题，采样 1 条回答，最多生成 128 token。本步骤禁用 SwanLab。

```bash
TEACHER_DEVICE=cuda:1 uv run --project local bash experiments/general-opd/local/run_torch.sh \
  --mode sync --steps 1 --batch-size 1 --group-size 1 --max-tokens 128 --sample-size 20 \
  --swanlab-mode disabled --output-dir outputs/general-opd-torch-smoke

NPROC_PER_NODE=1 TEACHER_DEVICE=cuda:1 \
  uv run --project local bash experiments/general-opd/local/run_verl.sh \
  --mode sync --steps 1 --batch-size 1 --group-size 1 --max-tokens 128 --sample-size 20 \
  --swanlab-mode disabled --output-dir outputs/general-opd-verl-smoke
```

先检查日志中的 `save/weights_path`。PyTorch 的路径指向保存目录。verl 的路径指向 checkpoint 中的 `adapter/`。

## 2. 同步训练

从基座训练 10 步，不读取短测权重。每步处理 4 道题，每题采样 4 条回答，每条最多 512 token。候选池最多 100 道题。回答逐条接受教师打分，不做组内奖励比较。

同步训练和下方异步示例都在线记录。首次运行其中之一前登录一次：

```bash
uv run --project local swanlab login
```

```bash
TEACHER_DEVICE=cuda:1 uv run --project local bash experiments/general-opd/local/run_torch.sh \
  --mode sync --steps 10 --batch-size 4 --group-size 4 --max-tokens 512 --sample-size 100 \
  --swanlab-mode online

NPROC_PER_NODE=1 TEACHER_DEVICE=cuda:1 \
  uv run --project local bash experiments/general-opd/local/run_verl.sh \
  --mode sync --steps 10 --batch-size 4 --group-size 4 --max-tokens 512 --sample-size 100 \
  --swanlab-mode online
```

两个后端都只在训练结束时保存。PyTorch 将适配器、分词器和训练状态写入 `outputs/general-opd-torch/opd-deepmath-qwen35-4b-sync`。verl 将 checkpoint 写入 `outputs/general-opd-verl/opd-deepmath-qwen35-4b-sync`，并在其中的 `adapter/` 导出适配器。

## 3. 如何阅读训练指标

| 指标 | 含义 |
| --- | --- |
| `data/datums` | 当前步实际参与训练的回答数 |
| `data/completion_tokens_mean` | 每条回答的平均 token 数 |
| `data/completion_tokens_total` | 当前步所有回答的 token 总数 |
| `data/completion_tokens_per_second` | 当前步所有回答的 token 总数 ÷ 整步训练耗时 |
| `opd/reverse_kl_mean` | 回答 token 上学生对数概率减教师对数概率的均值 |
| `opd/reverse_kl_std` | 逐 token 对数概率差的标准差 |
| `torch/loss`、`verl/*` | 两个后端各自记录的训练指标，对应原示例的 `trainer/*` |

本页启动脚本默认使用 `--loss-reduction sum`。PyTorch 的 `torch/loss` 是整步回答 token 损失之和；改为 `token_mean` 时除以整步回答 token 数。

结合多步日志查看反向 KL 是否趋稳、回答是否突然变短、损失是否出现 NaN 或异常尖峰。KL 下降不等于正确率提高。本章训练只读取 `question`，没有独立的本地数学评测入口。

## 4. 从同步切换到异步

将同步训练命令中的 `--mode sync` 改为 `--mode async`。给 PyTorch 加上 `--output-dir outputs/general-opd-torch-async`，或给 verl 加上 `--output-dir outputs/general-opd-verl-async`。保留其余参数，包括 `--swanlab-mode online`。异步入口提交批内的采样和打分请求，兼容的采样请求可以合批，教师打分仍在本地串行执行。蒸馏目标不变，默认权重名以 `-async` 结尾。
