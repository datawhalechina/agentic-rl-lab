# Score Centering 快速启动

所有命令均从仓库根目录运行。使用仓库锁定的 Python 环境。只有采样、训练、评测或上传日志时才需要登录 PyTRIO 和 SwanLab；从已有记录重绘图片可以离线完成。

## 环境与数据

```shell
uv sync --frozen
uv run --frozen trio login
uv run --frozen swanlab login
```

脚本首次运行时自动加载 `openai/gsm8k` 的 `main` 配置。首轮使用种子 42，固定测试子集为 64 题。原始训练 JSON 保存在本章 `outputs/`。

## 首轮短训：最少跑哪几项？

最小实验跑三组：单独 SC（`sc`）、CISPO + SC（`tis-sc`）和 CISPO（`tis`）。每组采样 20 轮，结束后自动贪心评测同一批 64 道题。按本次 PyTRIO 账单，三组训练共 ¥10.02，三次终评共 ¥0.18，合计 ¥10.20。第一条命令是可选的离线梯度测试。

```shell
uv run --frozen python experiments/score-centering/test_loss.py
uv run --frozen python experiments/score-centering/train.py --method sc
uv run --frozen python experiments/score-centering/train.py --method tis-sc
uv run --frozen python experiments/score-centering/train.py --method tis
uv run --frozen python experiments/score-centering/analysis.py --reference experiments/score-centering/outputs/gsm8k-tis-s42.json experiments/score-centering/outputs/gsm8k-sc-s42.json experiments/score-centering/outputs/gsm8k-tis-sc-s42.json
```

要复现正文完整的首轮对照，再补一次 Base 评测与 IS、PPO 两组短训。Base 单独评测实付 ¥0.09；PPO 复用 PyTRIO 内置裁剪目标，训练实付 ¥1.17，终评 ¥0.08。

```shell
uv run --frozen python experiments/score-centering/eval.py --name gsm8k-base-s42
uv run --frozen python experiments/score-centering/train.py --method naive-is
uv run --frozen python experiments/score-centering/train.py --method ppo
uv run --frozen python experiments/score-centering/analysis.py
```

训练入口自动保存 checkpoint 并做固定集评测。要保留多次试跑的记录，用 `--name` 指定新的实验名，再将对应的结果文件路径传给 `analysis.py`。要从已保存的训练记录补做评测，可运行以下命令。

```shell
uv run --frozen python experiments/score-centering/eval.py --record experiments/score-centering/outputs/gsm8k-sc-s42.json
```

## 校准与第二轮压力档

这里的“压力档”指延迟同步采样器。负责出答案的模型继续用旧权重，负责学习的模型每实际更新 16 次，才把这期间学到的内容同步给采样器。这样可以观察两边逐渐拉开后，概率比、验证曲线和最终答题数会怎样变化。

校准会回读首轮 IS、CISPO、SC、CISPO + SC 四个采样 checkpoint。若要从头复现，先在自己的账号完成这四组训练。校准脚本随后用独立轨迹选出刷新间隔，本次实验选中 16。压力档三组都使用训练种子 31415。已有完整校准结果时可跳过第一条命令。

```shell
uv run --frozen python experiments/score-centering/staleness_calibration.py
uv run --frozen python experiments/score-centering/staleness_trial.py --method tis --condition pressure --seed 31415
uv run --frozen python experiments/score-centering/staleness_trial.py --method tis-sc --condition pressure --seed 31415
uv run --frozen python experiments/score-centering/staleness_trial.py --method sc --condition pressure --seed 31415
```

## 离线复算与重绘

完成首轮五组、校准和三组压力实验后，下面三条命令会读取本章 `outputs/` 中的记录，复核逐题得分、汇总验证曲线并生成正文四张指标图。已有记录放在其他位置时，作图命令支持 `--outputs <记录目录>`。只想看本次实验的逐步指标，可以直接打开 [SwanLab 公开记录](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/v1/zl9p4a/runs)。

```shell
uv run --frozen python experiments/score-centering/analysis.py
uv run --frozen python experiments/score-centering/staleness_summary.py
uv run --frozen python experiments/score-centering/plot_results.py
```

四张指标图会写入本章的 `images/` 目录。
