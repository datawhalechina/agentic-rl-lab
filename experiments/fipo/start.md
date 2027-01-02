# FIPO 快速启动

所有命令都从仓库根目录执行。先在 CPU 上验证[核心损失](./loss.py)，再决定是否启动远端训练。公式、参数表和本地实测结果见[章节正文](./readme.md)。

## 第一步：离线验证，不调用付费服务

已有 PyTorch 和 pytest 的环境可以直接运行下面两条命令。运行期间无需下载模型、登录账号或访问 Hugging Face。

```shell
python -m pytest -v experiments/fipo/test_loss.py
python experiments/fipo/analysis.py --simulate --benchmark
```

如果尚未安装依赖，可以用 uv 创建独立的临时环境。首次安装需要联网，命令不会改写项目依赖。

```shell
uv run --no-project --with torch --with pytest python -m pytest -v experiments/fipo/test_loss.py
uv run --no-project --with torch python experiments/fipo/analysis.py --simulate --benchmark
```

[测试](./test_loss.py)使用本地张量、离线算术题和模拟客户端。仿真输出两行 `simulation`，分别对应 GRPO 和 FIPO。随后六行 `benchmark` 列出每个长度的毫秒耗时和最大绝对误差。想检查同步间隔的作用，可固定种子，把下面两次结果追加到同一份 JSONL。

```shell
python experiments/fipo/analysis.py --simulate --steps 60 --seed 42 --sync-every 1 --output-jsonl experiments/fipo/outputs/cpu.jsonl
python experiments/fipo/analysis.py --simulate --steps 60 --seed 42 --sync-every 4 --output-jsonl experiments/fipo/outputs/cpu.jsonl
```

在这个表格策略中，每步同步时采样和训练共用相同的概率，`policy_kl` 应为 0，`influence_mean` 应为 1。把间隔改成 4 后，再观察首位和后续位置的梯度。

## 第二步：登录并运行 GSM8K 对照训练

以下步骤使用仓库锁定的环境，需要 Python 3.13 或更高版本。PyTRIO 的采样、训练和终评可能产生费用。即使关闭 SwanLab 日志，模型计算仍在远端执行。

```shell
uv sync --frozen
uv run --frozen trio login
uv run --frozen swanlab login
```

[训练脚本](./train.py)首次运行会加载 `openai/gsm8k` 的 `main` 配置。两组都从 `Qwen/Qwen3.5-4B` 出发，LoRA rank 为 32，学习率为 `4e-5`。以下命令各抽 80 道训练题，按同样的顺序分成 20 轮。每轮 4 题，每题 8 条回答，每条最多 384 个 token。

```shell
uv run --frozen python experiments/fipo/train.py --method grpo --steps 20 --batch-size 4 --group-size 8 --sync-every 4 --max-tokens 384 --learning-rate 4e-5 --seed 42 --eval-count 64 --name gsm8k-grpo-s42
uv run --frozen python experiments/fipo/train.py --method fipo --steps 20 --batch-size 4 --group-size 8 --sync-every 4 --max-tokens 384 --learning-rate 4e-5 --seed 42 --eval-count 64 --name gsm8k-fipo-s42
```

每次启动都要使用未占用的实验名。以 FIPO 为例，`experiments/fipo/outputs/gsm8k-fipo-s42.jsonl` 逐轮追加训练指标，`gsm8k-fipo-s42.json` 保存实际配置、采样权重路径、训练历史和终评结果。全对或全错的组没有组内差异，整轮都没有有效组时不会更新参数，可对照 `train/updates` 和 `train/sampler_lag` 检查。

训练和评测入口都提供 `display_name` 和 `description`。仓库锁定的 PyTRIO 0.2.11 构造接口不接收这两个参数，[兼容函数](./rollout.py)按接口签名传递支持的字段，旧版客户端可能看不到自定义名称。

要单独考察 Future-KL 加权，可额外跑以下对照。它保留 FIPO 的非对称 PPO 裁剪和 Dual-Clip。`--gamma` 优先于 `--decay-rate`，`--clip-low none`、`--clip-high none`、`--dual-clip none` 和 `--safety-threshold none` 可分别关闭对应限制。

```shell
uv run --frozen python experiments/fipo/train.py --method fipo --alpha 0 --sync-every 4 --name fipo-no-weight
uv run --frozen python experiments/fipo/train.py --help
```

## 第三步：固定评测题目，逐题配对

正常训练结束后会自动评测。两组都从 GSM8K 测试集按种子 42 抽 64 道题，温度为 0，每题生成一次。若权重已保存但终评中断，[评测脚本](./eval.py)可按 JSON 里的配置补评。已有 `answers` 时只在本地复核逐题结果和汇总指标，记录不完整时会报错，不重复采样。

```shell
uv run --frozen python experiments/fipo/eval.py --record experiments/fipo/outputs/gsm8k-fipo-s42.json
```

需要单独评测基座时，省略 `--weights`。要评测另一份采样权重，在同一条命令上加 `--weights` 和训练 JSON 中的 `checkpoint` 值，并更换 `--name` 和 `--output`。

```shell
uv run --frozen python experiments/fipo/eval.py --count 64 --seed 42 --max-tokens 384 --name gsm8k-base-s42 --output experiments/fipo/outputs/gsm8k-base-s42.json
```

两份训练 JSON 都保存了完整配置、逐轮题号、逐题结果和汇总指标后，即可离线比较。第一个文件是参照组，后面可以跟多个实验文件。直接使用 `--compare` 也会查找下面这两个默认文件。

```shell
python experiments/fipo/analysis.py --compare experiments/fipo/outputs/gsm8k-grpo-s42.json experiments/fipo/outputs/gsm8k-fipo-s42.json
```

`wrong->right` 表示 GRPO 答错而 FIPO 答对的题数，`right->wrong` 表示反向变化，两者相减才是净增题数。[分析脚本](./analysis.py)会复核逐题判分、题集和评测设置。若脚本提示题集不同，先核对两份记录的 `eval_seed`、`eval_count` 和题号，再用相同设置重新评测。
