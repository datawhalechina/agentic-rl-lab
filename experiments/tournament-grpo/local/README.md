# 在本地 GPU 上运行 Tournament-GRPO

用单张 GPU 训练 Qwen3.5-4B 搜索资料并写研究报告。训练裁判比较同题报告，按累计胜场和输出格式给奖励。评测先生成报告，再用独立的 RACE 裁判评分。

## 0. 安装并登录

先[安装本地运行环境](../../../local/README.md#安装)。从仓库根目录运行本页命令。训练、报告生成和 RACE 评分都在线记录到 SwanLab 的 `tournament-grpo` 项目，先登录一次。

```bash
uv run --project local swanlab login
```

## 1. 准备数据

```bash
uv run --project local python experiments/tournament-grpo/prepare_data.py \
  --base-model Qwen/Qwen3.5-4B
```

脚本在 `experiments/tournament-grpo/datasets/` 保存固定版本的原始数据，用基座 tokenizer 计算 user 消息和工具 schema 的长度，去掉超过 4096 个 token 的题目，然后写入 `train.jsonl` 和 `val.jsonl`。筛长不包含训练时的研究 system prompt。训练读取 `train.jsonl`，评测读取 `deep_research_bench/` 下的 `query.jsonl`、`criteria.jsonl` 和 `reference.jsonl`。更换 tokenizer 时，用新基座重新准备数据。

## 2. 配置检索和裁判

从模板创建章内 `.env`。已有文件时保留原配置。

```bash
cp -n experiments/tournament-grpo/.env.example experiments/tournament-grpo/.env
```

打开 `experiments/tournament-grpo/.env`，手动填写实际要用的密钥。模板已经给出本例的服务地址和模型名。

| 阶段 | 需要填写或核对的配置 |
| --- | --- |
| 训练、生成报告 | 填写 `DEEPSEEK_API_KEY`。Jina 默认用 `https://r.jina.ai`，`JINA_API_KEY` 可留空。未设置 `JINA_RATE_LIMIT_RPM` 时，默认每分钟最多 20 次。 |
| 训练 | 本例用 `TOURNAMENT_JUDGE_BACKEND=jev`、`TOURNAMENT_JUDGE_API_URL=https://api.typesafe.ai/v1/systemone` 和 `TOURNAMENT_JUDGE_MODEL_NAME=jev-1.14.0`。填写 `TOURNAMENT_JUDGE_API_KEY`。 |
| RACE 评分 | 本例用 `RACE_JUDGE_API_URL=https://api.deepseek.com/v1/responses` 和 `RACE_JUDGE_MODEL_NAME=deepseek-flash`。填写 `RACE_JUDGE_API_KEY`。 |

检索和裁判请求不读取 shell 的 `HTTP_PROXY` 或 `HTTPS_PROXY`。可分别用 `DEEPSEEK_SEARCH_PROXY` 和 `JINA_READER_PROXY` 配置搜索和网页读取代理，也可用 `JINA_READER_BASE_URL` 切换网页读取地址。裁判接口必须从运行机器可达。

## 3. 单步验收

这一步可选。用 PyTorch 为 1 道题采样 8 条轨迹，检查裁判和策略更新。直接运行正式训练时可跳到第 4 节。使用 verl 时，完成第 0–2 节后跳到第 7 节。

```bash
uv run --project local python experiments/tournament-grpo/local/train_torch.py \
  --max-steps 1 --questions-per-batch 1 --group-size 8 --save-every 10 \
  --swanlab-mode online --run-name tournament-grpo-smoke
```

手动检查 `experiments/tournament-grpo/outputs/tournament-grpo-smoke/train.jsonl`。验收条件是 `metrics` 中的 `judge/comparisons` 为 28，且 `reward/has_answer` 大于 0。裁判结果写入 `judge.jsonl`。最后一步总会保存，因此短测会写出 `checkpoint-step-1.json`。

## 4. 训练 20 步

正式训练从头开始。每步 8 题，每题 8 条轨迹，共 64 条轨迹、224 场裁判比较。裁判连续 3 次请求失败后，脚本停止训练，不会随机选胜者。

```bash
uv run --project local python experiments/tournament-grpo/local/train_torch.py \
  --learning-rate 4e-5 \
  --max-steps 20 --questions-per-batch 8 --group-size 8 --save-every 10 \
  --swanlab-mode online --run-name tournament-grpo-20step
```

输出在 `experiments/tournament-grpo/outputs/tournament-grpo-20step/`。脚本逐步写入 `train.jsonl` 和 `judge.jsonl`，在第 1、10、20 步写出轨迹，在第 10、20 步保存 `checkpoint-step-<N>.json` 和对应的适配器目录。若重新从头训练，换一个运行名和输出目录，避免向旧日志追加或撞上已有 checkpoint。

### 4.1 从第 10 步继续到第 20 步

如果第 10 步已保存、原训练中断且尚未完成第 20 步，修好故障后可用下面的命令续训。保留 checkpoint JSON 和 `sampler_path` 指向的目录，其中 `training_state.pt` 保存优化器和累计步数。保持基座及版本、数据及顺序、每步题数、分组、种子和训练裁判不变。请在原仓库根目录执行，不要用新的 `--revision` 覆盖适配器版本。

```bash
uv run --project local python experiments/tournament-grpo/local/train_torch.py \
  --learning-rate 4e-5 \
  --max-steps 20 --questions-per-batch 8 --group-size 8 --save-every 10 \
  --resume experiments/tournament-grpo/outputs/tournament-grpo-20step/checkpoint-step-10.json \
  --swanlab-mode online --run-name tournament-grpo-20step-resumed
```

`--max-steps` 是累计目标。续训的第 20 步 checkpoint 保存在 `experiments/tournament-grpo/outputs/tournament-grpo-20step-resumed/`，第 5 步两条 checkpoint 命令都要改用这个目录。

## 5. 评测 Deep Research Bench

比较基座和第 20 步时，使用同一基座及版本、同一批题和同一个 RACE 裁判。默认处理全部 100 题，每题贪心生成 1 份报告。生成只需要检索，评分只需要 RACE 裁判。两阶段使用同一模型、权重和输出根目录。

Torch 训练和报告生成的每条轨迹最多调用 4 次工具，每次搜索取前 3 条结果。

### 5.1 生成报告

```bash
uv run --project local python experiments/tournament-grpo/local/eval_torch.py generate \
  --base-model Qwen/Qwen3.5-4B --batch-size 16 --swanlab-mode online

uv run --project local python experiments/tournament-grpo/local/eval_torch.py generate \
  --batch-size 16 --swanlab-mode online \
  --checkpoint experiments/tournament-grpo/outputs/tournament-grpo-20step/checkpoint-step-20.json
```

### 5.2 用 RACE 评分

先完成报告生成，再用 RACE 打分：

```bash
uv run --project local python experiments/tournament-grpo/local/eval_torch.py score \
  --base-model Qwen/Qwen3.5-4B --judge-concurrency 8 --swanlab-mode online
```

```bash
uv run --project local python experiments/tournament-grpo/local/eval_torch.py score \
  --judge-concurrency 8 --swanlab-mode online \
  --checkpoint experiments/tournament-grpo/outputs/tournament-grpo-20step/checkpoint-step-20.json
```

生成或评分中断后，保留结果和身份记录，重跑原命令。生成续跑需保持模型、权重、题目范围、生成参数和检索配置不变。评分续跑需保持裁判、参考报告、评分标准和已评分文章不变。若要先评测前 4 题，给 `generate` 加 `--limit 4`，并为生成和评分指定同一个独立的 `--output-dir`。

## 6. 查看结果

训练曲线见 SwanLab 的 `tournament-grpo` 项目。Torch 训练还将 SwanLab 日志写入本次训练目录下的 `swanlog/`。先看 `reward/*` 和 `rollout/*`，指标含义见[算法讲解](../readme.md)第 7 节。

评测默认在 `experiments/tournament-grpo/outputs/drb/` 下按基座和权重分目录。基座结果在 `Qwen--Qwen3.5-4B/base/`；checkpoint 的权重子目录名由 `sampler_path` 转换而来。生成写出 `trajectories.jsonl`、`articles.jsonl` 和 `generation-summary.json`。评分在权重子目录下的 `race/deepseek-flash/` 保存 `race-results.jsonl` 和 `race-summary.json`。比较时先核对 `race/questions`，再看 `race/overall_score` 和各维度得分。

## 7. 附录：可选操作

### 7.1 检查训练裁判接口

填好训练裁判配置后，可以在训练前单独检查接口。命令会向裁判发出真实请求，不启动训练。

```bash
uv run --project local python experiments/tournament-grpo/judge.py
```

### 7.2 用 verl 训练 20 步

先转换 20 步的数据，每步 8 题。脚本写出 `experiments/tournament-grpo/local/data/train-step20.jsonl`。改步数或每步题数时，同时修改转换和训练参数，并为新的数据配置另设转换文件。

```bash
uv run --project local python experiments/tournament-grpo/local/prepare_verl.py \
  --max-steps 20 --questions-per-batch 8 \
  --output experiments/tournament-grpo/local/data/train-step20.jsonl &&
SWANLAB_MODE=online uv run --project local bash experiments/tournament-grpo/local/train_ppo.sh \
  actor_rollout_ref.model.path=Qwen/Qwen3.5-4B actor_rollout_ref.model.lora_rank=32 \
  actor_rollout_ref.actor.optim.lr=4e-5 actor_rollout_ref.rollout.seed=42 \
  "data.train_files=$PWD/experiments/tournament-grpo/local/data/train-step20.jsonl" \
  trainer.total_training_steps=20 data.train_batch_size=8 actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.actor.checkpoint.save_lora_only=false \
  trainer.save_freq=10 'trainer.logger=[console,swanlab]'
```

训练命令保存完整模型分片，供评测脚本导出基座和适配器。磁盘须容纳每次保存的分片及评测时导出的模型。重跑时另设训练目录，避免复用旧导出。

verl 用单卡 FSDP2 训练、用 vLLM 采样。checkpoint 在 `outputs/tournament-grpo-verl/global_step_<N>/actor/`，SwanLab 日志在同一训练目录下的 `swanlog/`。verl 默认不续训。第 4 步的 `--resume` 只读取 PyTorch 的 checkpoint JSON。若要对照 verl 自带的 GRPO 和 vanilla PPO，在训练命令前再加 `CONFIG_NAME=verl_native SWANLAB_LOG_DIR="$PWD/outputs/tournament-grpo-verl-native/swanlog"`。此配置仍使用本章的训练裁判，checkpoint 在 `outputs/tournament-grpo-verl-native/global_step_<N>/actor/`。

### 7.3 评测 verl 的第 20 步

使用 `actor` 目录，不使用 PyTorch checkpoint JSON。脚本在需要时先导出权重，再调用同一个评测入口。

```bash
uv run --project local bash experiments/tournament-grpo/local/eval_verl.sh \
  outputs/tournament-grpo-verl/global_step_20/actor generate \
  --base-model Qwen/Qwen3.5-4B --batch-size 16 --swanlab-mode online \
  --output-dir outputs/tournament-grpo-verl-eval
```

生成完成后，用同一个 `actor` 目录和输出根目录评分。

```bash
uv run --project local bash experiments/tournament-grpo/local/eval_verl.sh \
  outputs/tournament-grpo-verl/global_step_20/actor score \
  --base-model Qwen/Qwen3.5-4B --judge-concurrency 8 --swanlab-mode online \
  --output-dir outputs/tournament-grpo-verl-eval
```

评测 `verl_native` 对照时，两条命令都改用 `outputs/tournament-grpo-verl-native/global_step_20/actor`，并将生成和评分的输出根目录改为 `outputs/tournament-grpo-verl-native-eval`。
