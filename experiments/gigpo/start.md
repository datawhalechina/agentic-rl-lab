# GiGPO × ALFWorld：与现有 GRPO 的受控对照

本章在 `experiments/alfworld` 的 PyTRIO 实现上移植 GiGPO 的两层优势估计。这里提供 GRPO/GiGPO 对照实验的设计和运行入口；已完成的 GiGPO 训练、第 20/40/60/80 步评测结果、实测耗时及费用见 [章节正文](./readme.md)。当前尚未在本实现下完成 GRPO 对照训练或重新评测 Base。

下文的 200 步双算法配置用于另行开展对照实验，执行会产生费用。要先验证小规模训练，可以在第 5 节把 `TRAIN_STEPS` 设为 `20`，再按第 6 节评测。需要复现正文中的四个评测点时，至少训练 80 轮，分别对保存的第 20、40、60、80 步权重运行评测。

本章目录为 `experiments/gigpo/`，不加章节编号。所有命令都在 **agentic-rl-lab 仓库根目录**执行，使用 Bash/Zsh；本地环境支持 macOS/Linux，Windows 请使用 WSL2/Linux 环境。

## 1. 对照什么，保持什么不变

对照方案包含两条独立训练线，从同一基座和相同初始化 seed 开始。

| 项目 | GRPO 对照 | GiGPO 实验 |
| --- | --- | --- |
| 入口 | `train.py --algorithm grpo` | `train.py --algorithm gigpo` |
| 基座 / LoRA | Qwen/Qwen3.5-4B / rank 32 | 相同 |
| 数据 | 原章节同一份 train，3,553 个游戏 | 相同文件、筛选和游戏顺序 |
| 训练预算 | 200 次外层迭代 | 200 次外层迭代 |
| 每次迭代 | 8 个游戏 × 每游戏 8 条轨迹 | 相同 |
| 采样调度 | 每次 1 个游戏，8 个游戏收齐后统一更新 | 相同 |
| 轨迹数预算 | 12,800 条 | 12,800 条 |
| 单轨迹限制 | 50 次环境交互 / 12,000 tokens | 相同 |
| 每轮输出限制 | 2,048 tokens | 相同 |
| 训练采样 | temperature=1.0，top_p=1.0 | 相同 |
| 上下文 / 工具 | 完整历史 / `alfworld_step` | 相同 |
| 奖励 | 成功 1，失败 0，每次非法动作扣 0.1 | 相同 |
| 宏观优势 | 同游戏轨迹奖励减组内均值，不除标准差 | 相同 |
| 微观优势 | 0 | 同观察步骤的折扣回报减组内均值 |
| 优化 | PPO clip 0.8/1.2，Adam lr=1e-6，β=0.9/0.95 | 相同 |
| 附加 rollout / critic / LLM judge | 无 | 无 |

网页展示了 **Step 80 checkpoint** 的评测结果；作者的[公开训练记录](https://swanlab.cn/@kmno4/llm-agent-rl-lab-alfworld/runs/qf70xfkn)实际运行了 **200 updates**。本章两种算法统一使用 200 次外层迭代，每 20 次保存 checkpoint。`max-steps` 是训练迭代数，`max-episode-steps` 才是一次游戏的动作数。

固定迭代数、游戏数与长度上限，不代表两种策略实际消耗相同 token 或执行相同动作数。代码同时记录实际采样 token、逻辑 prefill token、训练 token、交互步数及 optimizer 更新次数。零优势批次会跳过更新但仍计入迭代预算；不要补跑额外迭代来人为凑齐更新次数。

### 低内存采样调度

训练默认 `--rollout-games-per-chunk 1`：同一轮只创建 1 个游戏的 8 个独立环境，采样结束并关闭这些环境后，再处理下一个游戏。收齐 8 个游戏、64 条轨迹后，统一计算优势、筛选 Datum，并至多执行 1 次 backward 和 1 次 optimizer 更新。整个外层迭代只创建一次 sampler，8 个游戏都使用同一份模型权重，不在游戏之间更新模型。

游戏编号、环境 seed、采样 seed、工具调用 ID 和轨迹顺序仍使用它们在完整批次中的位置；GiGPO 的 anchor 仍限制在各自游戏组内。离线测试在固定采样输出条件下核对逐游戏方式与原整批方式的请求、完整轨迹、优势及 PPO Datum 一致，也检查异常时环境被关闭。远程采样的调度和浮点实现仍可能影响具体生成结果，不能据此保证逐 token 复现历史运行。

默认最多同时存在约 8 个环境子进程，而原整批方式可同时存在 64 个。当前训练批次的 64 条轨迹和训练数组仍需要保留，内存不会降到零，也不能仅凭离线测试保证任意 16GB 主机都能稳定运行。每轮日志写入完成后释放本轮轨迹、Datum 和训练结果，避免下一轮工作进程继续继承上一轮的大对象。分批可能改变耗时、缓存和费用，这些指标需重新实测。GRPO 与 GiGPO 应使用相同调度；`analysis.py` 会校验 `rollout_games_per_chunk` 一致。设置为 8 可回到 8 个游戏同时采样，但不适合此次内存不足的机器。

### GiGPO 的具体定义

令 `r[i,t] = -0.1 * invalid[i,t]`，在轨迹最后一步额外加 `1[won]`：

```text
R_i     = sum_t r[i,t]                         # 与原章节总奖励完全一致
A_epi_i = R_i - mean_j(R_j)                    # 每条轨迹等权
G_it    = sum_(k>=t) gamma^(k-t) * r[i,k]       # gamma=0.95
anchor  = (本次游戏组 ID, 动作执行前的原始 observation)
A_step  = G_it - mean(G of all occurrences of this anchor)
A_it    = A_epi_i + step_weight * A_step       # step_weight=1.0
```

默认采用论文中的 **不除标准差变体（GiGPO w/o std）**，以保持原章节 GRPO 的优势尺度。单元素 anchor 组的微观优势为 0。同一游戏组内的所有访问都参与分组，允许跨时间步、也允许同一轨迹重复访问；不同游戏组不混合。使用动作前的观察，不把未来结果、动作内容、时间步编号或完整历史放入 anchor。

每步合成优势只赋给该步真实生成的 assistant tokens；system/user/tool tokens 的优势为 0。模型输入、原始 completion tokens 和 old logprob 保持原章节的严格前缀对齐。即使宏观优势为 0，只要某一步合成优势非零，仍保留该轨迹训练。

默认 anchor 与官方 ALFWorld 实现一样，是原始文字观察的精确匹配，**不是完整的隐藏 PDDL 状态**。部分可观测环境中，相同观察可能对应不同隐藏状态或不同历史；尤其是反复出现的短反馈。主实验保留这一限制并报告匹配率。`--anchor-mode observation_actions` 可将可用动作集合也加入键，用于更保守的补充消融，但不得混作主实验。完整历史本身不作为键，否则通常会使后续步骤几乎无法跨轨迹匹配。

### 与论文/当前官方实现的边界

- 这是针对本仓库的算法移植与受控实验，不能用论文的成功率作为本配置的预期结果。
- 使用 Qwen3.5-4B、LoRA、PyTRIO、完整历史、8×8 轨迹、200 次迭代、无额外 KL 项。论文使用了不同模型、执行框架、上下文结构、奖励尺度及训练预算。
- 宏观优势按每条轨迹等权，保持 `experiments/alfworld` 一致。当前官方代码还支持按步骤统计宏观均值；这里没有引入长度加权。
- 本章按论文折扣回报公式对上述完整 `r[i,t]` 求和，因此未来非法动作惩罚也被折扣。当前官方代码是在计算环境回报后再减当前步骤的非法惩罚；这是为保持本仓库奖励语义而明确选择的差异。
- 同一 raw observation 的策略上下文可能不同，因此这里的微观比较是可观测状态的近似分组，不宣称获得了完整 Markov 状态或原论文的所有理论保证。

## 2. 安装并登录

需要 Python 3.13 或以上，推荐 Python 3.13；远程 PyTRIO 承担模型训练和采样，本机运行文字环境。先安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，再执行：

```bash
uv sync --frozen --extra alfworld
export ALFWORLD_DATA="$PWD/experiments/alfworld/datasets/alfworld"
uv run trio login
uv run swanlab login
```

以上 `uv run` 调用的是项目环境中的 `trio login`、`swanlab login`。本实验不需要搜索 API Key，也没有额外 LLM judge。`.env.example` 只提供可选的 SwanLab 环境变量模板；CLI 登录足够。脚本不会自动读取 `.env`，若选择环境变量认证，应在运行进程前导出变量。

## 3. 本地验证与数据准备

先运行不访问远程训练服务的测试：

```bash
uv run --extra alfworld python -m unittest discover -s experiments/gigpo/tests -v
```

测试包括手算回报、GRPO 原函数对照、token/logprob 对齐、零宏观优势仍保留微观信号，以及使用假 sampler/假环境的训练→checkpoint→评测闭环。**离线通过不等于真实 PyTRIO 或真实 ALFWorld 环境已经跑通。**

离线对照测试优先读取同级的 `experiments/alfworld/`；在尚未迁移的旧本地仓库中，兼容读取原 ALFWorld 章节目录。运行和数据准备的默认路径始终使用新版 `experiments/` 布局。

原实验使用 PyTRIO 0.2.9 和 SwanLab 0.9.2。当前上游锁文件使用 PyTRIO 0.2.11 和 SwanLab 0.10.4。运行新实验时以仓库的 `uv.lock` 为准，续训历史实验时请保留原环境及代码快照。

原实验的 PyTRIO 0.2.9 没有原训练脚本调用的 `Datum.validate_loss_inputs()`。本章在提交前自行检查 PPO 数组的类型、长度与有限值；两种算法共用这项修正。对照测试仅给原函数临时补上同等校验，随后逐项比较构造出来的 Datum，不修改 `experiments/alfworld/`。

首次下载数据：

```bash
uv run --extra alfworld python experiments/gigpo/prepare_data.py --download
```

已有 `experiments/alfworld` 数据时复用它，不需要再次下载：

```bash
uv run --extra alfworld python experiments/gigpo/prepare_data.py
```

默认检查 train=3,553、valid_seen=140、valid_unseen=134，输出 `experiments/gigpo/outputs/data-manifest.json`，其中保存内容指纹和游戏 ID。数量不符时先检查版本和下载完整性；`--allow-different-counts` 仅用于有意采用其他数据版本的实验，不能再声称复用了原固定评测集。

数据默认与 `experiments/alfworld/` 共享。旧本地仓库中的已有数据也可以通过 `--data-root` 指定，不必重新下载；此时将 `ALFWORLD_DATA` 设置为同一数据根目录。

使用其他数据位置时，在准备、训练、评测三类命令中传相同的 `--data-root /absolute/path/to/alfworld`。

## 4. 真实服务的短验证（会计费）

接下来首次调用 PyTRIO。先对两种算法各做 1 次小批次训练，确认环境、模型输出、训练与 checkpoint 链路：

```bash
for algorithm in grpo gigpo; do
  uv run --extra alfworld python experiments/gigpo/train.py \
    --algorithm "$algorithm" \
    --max-steps 1 --games-per-batch 1 --group-size 8 \
    --max-episode-steps 10 --save-every 0 \
    --run-name "alfworld-${algorithm}-smoke" \
    --output-dir "experiments/gigpo/outputs/${algorithm}-smoke" \
    --swanlab-mode online || break
done
```

检查 `metrics.jsonl` 的 `train/update_skipped`。若为 1，该次只验证了采样/保存，没有实际梯度更新；选择新的输出目录、增加少量迭代或换游戏检查，不能据此报告端到端训练成功。短验证 checkpoint 不用于正式对比，正式训练重新从基座初始化。

对于曾经 OOM 的机器，还应按第 5 节的完整 8×8 配置做连续多轮检查：将 `TRAIN_STEPS` 临时设为 3，给运行名和输出目录添加 `memorycheck` 后缀，并在另一终端用 `watch -n 2 free -h` 观察内存与 swap。保留 50 次动作和完整 token 上限，这样才能验证实际批次规模；1 个游戏、1 轮的小测试不足以证明 200 轮运行稳定。通过后使用新的输出目录，从基座重新开始正式训练。

## 5. 正式的 GRPO 与 GiGPO 成对训练

预算只在这里改一次。默认与作者公开日志中的完整训练轮数一致，使用 `TRAIN_STEPS=200`；若先做较低预算探索，可改为 `TRAIN_STEPS=20` 或 `TRAIN_STEPS=80`，两种算法必须同步改变。

```bash
TRAIN_STEPS=200
EXPERIMENT_SEED=42

for algorithm in grpo gigpo; do
  uv run --extra alfworld python experiments/gigpo/train.py \
    --algorithm "$algorithm" \
    --base-model Qwen/Qwen3.5-4B --lora-rank 32 \
    --train-split train --seed "$EXPERIMENT_SEED" \
    --max-steps "$TRAIN_STEPS" --games-per-batch 8 --group-size 8 \
    --rollout-games-per-chunk 1 \
    --max-episode-steps 50 --max-trajectory-tokens 12000 \
    --max-assistant-tokens 2048 --temperature 1.0 --top-p 1.0 \
    --learning-rate 1e-6 --beta1 0.9 --beta2 0.95 \
    --weight-decay 0.0 --grad-clip-norm 1.0 \
    --ppo-clip-low 0.8 --ppo-clip-high 1.2 \
    --gamma 0.95 --step-weight 1.0 --anchor-mode observation \
    --save-every 20 \
    --run-name "alfworld-${algorithm}-s${EXPERIMENT_SEED}" \
    --output-dir "experiments/gigpo/outputs/${algorithm}-s${EXPERIMENT_SEED}" \
    --swanlab-mode online || break
done
```

`grpo` 模式忽略微观项，按原章节 reward 减均值；同一组原始轨迹的 Datum 与原章节一致，此项由离线测试核对。GRPO 与 GiGPO 各有独立的 LoRA 训练客户端，不会把 GRPO 的最终权重接着用于 GiGPO。

200 次迭代会保存 20/40/60/80/100/120/140/160/180/200 和 final 的 state、sampler weights；第 200 轮和 final 是同一训练终点的两组命名存档。默认没有第 50 轮的额外保存点，如需其他中间点，可显式添加 `--checkpoint-steps`。若某批次没有更新，checkpoint 编号仍表示采样迭代数。保存 checkpoint 不会自动运行验证集评测，评测按第 6 节单独执行。

每次运行会在输出目录生成：

```text
run.json             # 参数、数据/代码指纹、版本、完成状态、checkpoint 路径
metrics.jsonl        # 每次迭代的游戏 ID、奖励、覆盖率、时间、token 与更新计数
training_trace.json  # 所有轮次的逐步优势、anchor 成员映射及训练状态
rollout_samples.json # 所有轮次的完整 assistant_text、多轮 messages 和环境反馈
```

重跑请使用新的 `--output-dir`。若要从 checkpoint 续训，请按下文「从保存的 checkpoint 继续训练」一节传入 `--resume-manifest` 并选择保存点。直接重复原来的训练命令不会自动恢复进度。

原始回答日志 `rollout_samples.json` 同样默认开启，GRPO 和 GiGPO 都记录，无需新增启动参数。一个文件的 `updates` 数组保存全部已完成采样的轮次，每轮包含 `update`、`sampled_after_optimizer_updates` 和 `trajectories`。`sampled_after_optimizer_updates` 表示采样时已经完成的优化器更新次数：第 1 轮是 0，说明这些回答来自本轮参数更新之前的策略。

每条轨迹保存游戏 ID、任务、完整 `messages`、最终是否成功和逐步 `steps`。每步的 `assistant_text` 原样保留采样流程取得的回答文本，包括换行、空白、工具调用格式错误的回答，不只保存解析后的 action；同时保存动作前 observation、action、tool response 和下一 observation。`trajectory_id`、`game_index`、`group_index` 以及步骤编号与 `training_trace.json` 一一对应，可据此把原始回答与优势、anchor 成员、是否进入训练关联起来。

日志在整轮 rollout 返回后、筛选 Datum 和执行梯度更新之前原子写入，因此未入选轨迹、零优势批次及后续优化失败的已采样轮次都会保留。若在该轮 rollout 尚未完成时中断，当前未完成批次不会写入，此前已保存轮次仍保留。文件存在只说明采样已记录，是否完成更新仍查看 `training_trace.json`。旧运行不会自动补出原始回答。

`run.json` 的 `rollout_samples` 和 `metrics.jsonl` 的 `samples_file` 记录此文件的位置。原始文本保存在训练机器的输出目录，不自动上传到 SwanLab；token 字段仍是数量、logprob 仍是均值，没有保存原始 token ID 和逐 token logprob 数组。该日志与优势日志都由 `disk_log.py` 写入：历史记录只保留在磁盘，写入器仅保存文件偏移和轮次编号。每次以最多 1MiB 的块复制旧内容到临时文件，再流式序列化当前轮并原子替换，避免读取或解析整份历史 JSON。文件大小和磁盘读写量仍随轮次增长，但历史日志不会随轮次线性累积在 Python 内存中。

例如，查看第 1 轮第 1 条轨迹的每一步完整回答（把路径改成实际输出目录）：

```bash
uv run python - experiments/gigpo/outputs/gigpo-s42/rollout_samples.json <<'PY'
import json
import sys
from pathlib import Path

log = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sample = next((item for item in log["updates"] if item["update"] == 1), None)
if sample is None:
    raise SystemExit("日志中尚无第 1 轮的完整采样。")
trajectory = sample["trajectories"][0]
print(trajectory["trajectory_id"], trajectory["game_id"])
for step in trajectory["steps"]:
    print(f"\n--- step {step['step']} ---")
    print(step["assistant_text"])
PY
```

逐步比较日志默认开启，GRPO 和 GiGPO 都记录，无需新增启动参数。每次运行只有一个 `training_trace.json`，顶层 `updates` 数组按轮次顺序保存全部明细，全零优势、跳过优化的轮次也记录。`metrics.jsonl` 每行的 `trace_file` 都指向这个文件，通过该行的 `update` 查找对应轮次；`run.json` 的 `training_trace` 保存文件名及外层格式版本 2。明细文件保存在运行训练的机器上，SwanLab 仍只记录汇总指标。

`updates` 中的每轮记录包含轮次、算法参数、训练状态，以及两部分明细：

- `trajectories`：每条轨迹的 `trajectory_id`、游戏 ID、游戏组 `group_id`、分支 `group_index`、奖励、宏观优势及 `steps`。每步记录动作、奖励、折扣回报、微观优势、加权微观优势、最终优势、`anchor_id`、组大小和组平均回报。
- `anchors`：每个 anchor 的原始动作前 `observation`、游戏组、组大小、不同轨迹数、平均折扣回报，以及完整 `members` 清单。每个成员包含轨迹 ID、步骤编号和折扣回报。步骤通过 `anchor_id` 查到 observation 和比较对象；`observation_actions` 模式还保存参与匹配的去重排序动作集合。

每轮还保存 `advantage_stats`，包含整个采样批次的优势诊断汇总。字段加上 `gigpo/` 前缀后，与 `metrics.jsonl` 和 SwanLab 的对应指标一致；优化尚未确认完成的轮次也会先保存这些统计。

轮次 `update` 和步骤 `step` 从 1 开始；`game_index`、`group_index` 从 0 开始。`u12:t0` 表示第 12 轮返回的第 1 条轨迹，`u12:a0` 表示该轮第 1 个 anchor。ID 在本次运行内唯一；跨运行比较时需同时带上运行目录。相同游戏在一个批次出现两次仍按不同 `group_id` 隔离。同轨迹的重复访问会作为不同成员保留，anchor 大小包含当前步骤自己，**不表示重复训练次数**。

训练参与情况分三个层次，避免把“匹配到”直接当成“已经训练过”：

| 字段 | 含义 |
| --- | --- |
| 轨迹 `selected_for_training` | 轨迹确实被装入本轮准备提交的 Datum 批次；来自实际筛选结果 |
| 步骤 `included_in_training` | 轨迹被选中，且这一步有 assistant completion tokens |
| 步骤 `has_training_signal` | 已包含的这一步最终优势非零；同一条入选轨迹仍可能包含零优势步骤 |
| 每轮 `training_status` / `optimizer_steps` | `completed` / `1` 表示优化器成功返回；`skipped` / `0` 表示没有可训练 Datum；`prepared` / `null` 表示已保存采样和比较明细，但尚未确认优化完成 |

每轮训练前先将 `prepared` 记录加入 `updates`，优化完成或跳过后通过磁盘偏移替换最后一条记录，不重复追加，也不把之前的轮次读回内存。每次保存先流式写入临时文件，再原子替换 `training_trace.json`，保留前面所有轮次。若进程中断、服务报错或最终日志写入失败，已发布的 JSON 仍是完整版本；最新一轮可能停留在 `prepared`，此时不能认定优化成功，也不能认定服务端一定没执行。日志本身不能恢复模型；续训需要下面介绍的 Train checkpoint。强制终止可能留下未发布的 `.tmp` 文件，以正式 `.json` 文件为准。

例如，查看第 12 轮、第 1 个游戏组、第 1 条分支的第 7 步及其全部比较对象（把路径改为实际 `--output-dir` 下的文件）：

```bash
uv run python - experiments/gigpo/outputs/gigpo-s42/training_trace.json <<'PY'
import json
import sys
from pathlib import Path

log = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
trace = next((item for item in log["updates"] if item["update"] == 12), None)
if trace is None:
    raise SystemExit("日志中还没有第 12 轮，请改用实际存在的轮次编号。")
trajectory = next(t for t in trace["trajectories"]
                  if t["game_index"] == 0 and t["group_index"] == 0)
step = next((s for s in trajectory["steps"] if s["step"] == 7), None)
if step is None:
    raise SystemExit("这条轨迹不足 7 步，请改用实际存在的步骤编号。")
anchor = next(a for a in trace["anchors"] if a["anchor_id"] == step["anchor_id"])
print(json.dumps({"update": trace["update"], "game_id": trajectory["game_id"],
                  "training_status": trace["training_status"],
                  "trajectory_id": trajectory["trajectory_id"],
                  "step": step, "anchor": anchor}, ensure_ascii=False, indent=2))
PY
```

明细会记录全部步骤，包括未入选轨迹、单成员 anchor 和非法动作；组平均回报使用所有成员，不能先把未入选轨迹删掉。成员清单每个 anchor 只存一份，不重复展开到每个步骤。文件不保存完整历史 prompt/token 数组，磁盘用量主要随步骤数和 observation 文本长度增长。GRPO 仍记录匹配关系以供对照，但其实际微观优势为 0；GiGPO 的 `step_weight=0` 会保留原始微观优势，而加权值为 0。

重点查看 SwanLab 和本地日志：

- `gigpo/nonzero_micro_fraction`：真正获得非零微观优势的步骤比例。
- `gigpo/cross_trajectory_step_fraction`：anchor 跨不同轨迹匹配的覆盖率。
- `gigpo/noninitial_matched_fraction`：排除所有轨迹都相同的首步，后续是否仍有匹配。
- `gigpo/micro_abs_mean`：微观信号的大小。
- reward/success_rate、invalid_actions、平均步数，以及各类 token 和 optimizer 更新次数。

下列诊断同样默认逐轮写入 `metrics.jsonl`，并通过 SwanLab 上报（`--swanlab-mode online` 时上传云端）：

| 指标 | 精确计算口径 |
| --- | --- |
| `gigpo/matched_nonzero_micro_fraction` | 所在 anchor 成员数 > 1 且微观优势非零的步骤数 / 所在 anchor 成员数 > 1 的步骤数 |
| `gigpo/informative_anchor_fraction` | 成员数 > 1 且折扣回报最大值与最小值之差 > `1e-12` 的 anchor 数 / 成员数 > 1 的 anchor 数 |
| `gigpo/noninitial_nonzero_micro_fraction` | 步骤编号 > 1 且微观优势非零的步骤数 / 步骤编号 > 1 的步骤数 |
| `gigpo/macro_abs_mean` | 全部步骤的宏观优势绝对值之和 / 总步骤数 |
| `gigpo/weighted_micro_abs_mean` | 全部步骤的 `abs(step_weight × micro_advantage)` 之和 / 总步骤数 |

所有诊断在筛选训练 Datum 之前计算，使用整个采样批次，包含未入选轨迹和同轨迹重复访问。比例统计中“微观优势非零”指绝对值 > `1e-12`；分母为 0 时记为 0。两项幅度指标按步骤平均，不按轨迹或 token 平均，因此较长轨迹对平均值的贡献更大；幅度计算保留实际数值，不按该阈值截断。

例如，100 个步骤中有 10 个匹配、其中 8 个具有非零微观优势，`nonzero_micro_fraction=0.08`，而 `matched_nonzero_micro_fraction=0.8`。前者看总体覆盖，后者看匹配后能否产生信号。`informative_anchor_fraction` 每个匹配组权重相同，不因某组成员多而增加权重；它依据原始折扣回报，所以 GRPO 也可能大于 0，但 GRPO 的实际微观优势及加权幅度仍为 0。GiGPO 设置 `step_weight=0` 时，原始微观优势比例仍可非零，加权幅度为 0。

这些诊断说明额外信号是否存在、来自哪些步骤；算法效果仍需用相同评测条件下的 GRPO/GiGPO 成功率对照判断。

如果除首步外几乎没有匹配、或微观优势一直为零，应如实报告；不要把一个实际退化成 GRPO 的运行称为 GiGPO 已验证有效。

### 从保存的 checkpoint 继续训练

恢复是 `train.py` 的可选模式。**不传 `--resume-manifest` 时，上一节的正常训练命令保持原有行为：从基座初始化 LoRA，从第 1 轮开始。** 传入该参数后才加载旧训练状态；GRPO 和 GiGPO 都使用同一接口，没有固定的恢复轮数。

使用者可以设置这些参数：

| 参数 | 含义 |
| --- | --- |
| `--resume-manifest PATH` | 原实验的 `run.json`，提供 checkpoint、训练配置和数据顺序 |
| `--list-checkpoints` | 只列出该记录里的保存点并退出；不读取游戏、不访问云端 |
| `--resume-step N` | 选择已经保存的第 N 轮 checkpoint |
| `--resume-state URI` | 按完整 Train checkpoint 路径选择，与 `--resume-step` 二选一；路径必须出现在该 manifest 中 |
| `--max-steps T` | 最终训练到第 T 轮，必须大于恢复点 N；省略时继承原计划终点 |
| `--save-every K` / `--checkpoint-steps ...` | 续训期间按全局轮数定期保存 / 额外保存 |
| `--run-name` / `--output-dir` | 新实验名称和新目录；省略时生成带时间戳的新名称，拒绝覆盖已有目录 |
| `--swanlab-project` / `--swanlab-mode` | 新实验的监控项目与上传模式 |
| `--dry-run` | 只做本地恢复检查并打印计划，不启动训练 |
| `--resume-allow-source-change FILE` | 修复代码后显式允许指定核心文件变化；可重复。默认严格拒绝变化，前后哈希写入 `run.json.resume.accepted_source_changes`，每次恢复都需重新指定 |

`--resume-step` 与 `--resume-state` 都省略时，选择 manifest 中轮数最大的保存点；同一轮有多个存档时选择最后记录的一项。也可以指定更早的保存点做重跑或延长一个已完成实验。没有出现在清单中的路径或轮数会被拒绝，不会根据 checkpoint 名字猜测进度。

先确认原进程已退出，保留原输出目录。把 `PREVIOUS_RUN` 改成自己的实验目录名，从仓库根目录列出可选 checkpoint：

```bash
PREVIOUS_RUN="gigpo-s42"  # 改成自己的原实验目录名
uv run --frozen --extra alfworld python experiments/gigpo/train.py \
  --resume-manifest "experiments/gigpo/outputs/$PREVIOUS_RUN/run.json" \
  --list-checkpoints
```

从列出的保存点选择恢复位置，再设置最终轮数。以下 `80` 和 `200` 仅为示例，都由使用者修改；选择 N、终点 T 后会执行 N+1～T，共 T−N 轮。原实验中 N 之后已执行但不在选定 checkpoint 内的更新需要重新采样和训练。

```bash
RESUME_STEP=80
TARGET_STEPS=200
RESUME_RUN="${PREVIOUS_RUN}-resume${RESUME_STEP}-$(date +%Y%m%d-%H%M%S)"

uv run --frozen --extra alfworld python -u experiments/gigpo/train.py \
  --resume-manifest "experiments/gigpo/outputs/${PREVIOUS_RUN:?请先设置原实验名}/run.json" \
  --resume-step "$RESUME_STEP" \
  --max-steps "$TARGET_STEPS" \
  --run-name "$RESUME_RUN" \
  --output-dir "$PWD/experiments/gigpo/outputs/$RESUME_RUN" \
  --swanlab-project agentic-rl-lab-gigpo \
  --swanlab-mode online \
  --dry-run
```

`--dry-run` 会核对游戏顺序、数据内容、核心实现和依赖版本，不会访问 PyTRIO 或创建输出目录。检查成功并排查原来的中断原因后，在同一个终端执行实际续训。`set -o pipefail` 使训练报错不会被 `tee` 的成功退出掩盖，终端输出另存为文件：

```bash
set -o pipefail
uv run --frozen --extra alfworld python -u experiments/gigpo/train.py \
  --resume-manifest "experiments/gigpo/outputs/${PREVIOUS_RUN:?请先设置旧实验名}/run.json" \
  --resume-step "${RESUME_STEP:?请先选择保存点}" \
  --max-steps "${TARGET_STEPS:?请先设置训练终点}" \
  --run-name "${RESUME_RUN:?请先设置续训实验名}" \
  --output-dir "$PWD/experiments/gigpo/outputs/$RESUME_RUN" \
  --swanlab-project agentic-rl-lab-gigpo \
  --swanlab-mode online 2>&1 | tee "$RESUME_RUN.console.log"
```

如果希望按路径选择，把两条命令中的 `--resume-step "$RESUME_STEP"` 一行替换为 `--resume-state "$RESUME_STATE"`，并提前将 `RESUME_STATE` 设为清单中完整的 `trio://.../weights/...` 路径。两种选择方式都会从 manifest 找到对应轮数、优化器更新次数和游戏位置。

- 使用 PyTRIO 的 `create_training_client_from_state_with_optimizer`，恢复 `state` 中的模型和优化器；不使用仅供推理的 `sampler_weights`。远端 checkpoint 必须仍然可访问，离线检查不能验证它是否被服务端删除。
- 默认继承旧配置，包括模型、LoRA、seed、学习率、采样参数、GiGPO 参数和低内存调度。这些影响训练语义的参数必须保持一致；可调整的续训终点、保存频率和日志选项见上表。游戏从原顺序的第 N+1 轮位置开始，优化器次数取第 N 轮记录，不能使用原运行退出时的最终计数。
- 新目录的 `metrics.jsonl` 复制旧实验的 1～N 轮，随后追加新 N+1～T 轮。旧记录内的日志引用改为绝对路径，旧目录中的文件保持原样。新的 `training_trace.json`、`rollout_samples.json` 只保存续训轮次；`run.json` 的 `first_update` 和 `history_manifest` 指明分段边界，因此归档时必须同时保存原目录与新目录。搬迁后需要相应更新历史日志路径。
- SwanLab 创建一个新实验，只上传新轮次，横轴沿用原全局编号：第 N+1 轮记为 `step=N`。历史曲线仍在旧实验，不会伪造为本次重新执行。汇总完整训练与做评测时使用新目录的 `run.json`。
- `run.json.resume` 保存父记录哈希、父版本信息、恢复点及被舍弃的已完成轮数。`analysis.py` 的主预算统计有效模型路径，另以 `recovery` 列出恢复额外开销；报错途中尚未落盘的工作无法完整计数，不能把有效 200 轮宣称为实际只付费运行了 200 轮。
- 恢复会核对核心算法与环境文件及包版本。仅在明确修复原因后，可用 `--resume-allow-source-change protocol.py` 单独允许这个文件的变化；数据顺序、超参数、包版本及其他核心文件仍必须相同。先检查 `--dry-run` 的 `accepted_source_changes`，不要修改旧 manifest 或伪造哈希。分析报告会标记 `implementation_changed_during_training`；中途变更协议的结果需如实说明，不能宣称全过程源码未变。为新增续训入口而修改的 `train.py` 和日志代码分别留存在父/子 provenance 中，不宣称全部源码相同，也不保证远端采样逐 token 重现。若需要严格成对比较，保留这项恢复记录并报告实现差异。
- 新版本遇到可捕获异常时，会在输出目录写入 `error.log`，并在 `run.json.error` 中写入错误类型与信息；旧运行不会自动补出该文件，主机断电或系统强杀也无法保证写入。

如果最终错误包含 `ControlAPIError: conflict`、`sampling-runs/.../renew` 和 HTTP 409，说明采样会话的凭据续期被 Control 服务拒绝。原实验使用的 PyTRIO 0.2.9 不把 409 列入通用 HTTP 自动重试范围，异常会传播给训练脚本。错误中的 `Refresh the resource state` 是状态冲突的通用提示，不能单凭它确定是资源过期、回收还是其他服务端状态变化；应保留完整报错、sampling run ID、actor ID、时间和 SDK 版本供服务端排查。

从 Train checkpoint 续训会创建新的训练客户端，再生成新的采样会话，而不是继续使用旧的 sampling run ID。这提供了恢复进度的途径，但不保证正在持续的服务故障已经消失；脚本没有对所有 409 做无限重试或重复提交优化器更新。

### 工具调用因消息结束标记被误判

若 `rollout_samples.json` 中出现完整的 `</tool_call><|im_end|>`，却记录 `valid_format=false`，旧解析器会把 Qwen 的消息结束标记误当成工具调用后的多余文本。修复后的解析器只接受末尾的单个 `<|im_end|>`（允许周围空白）；额外解释、多个调用和其他尾部内容仍会被拒绝。原始 assistant 文本、completion tokens、old logprobs 和下一轮真实 token 前缀均保留，训练与评测、GRPO 与 GiGPO 共用这项修复。

此前离线测试的假 sampler 没有返回这个结束标记，因此未覆盖这一真实服务边界；现在加入了对应回归测试。离线测试只能确认解析和数据对齐，恢复后还应检查实际工具调用有效率和轨迹。为什么某次远程采样开始把结束标记包含在 `sequence.text` 中，需要对照旧样本或服务端信息，不能仅凭这个现象断定 checkpoint 损坏。

已用错误奖励更新过的异常续训 checkpoint 不应作为正常实验继续使用。保留异常日志，回到异常发生前的保存点；同步修复后先用新名称、测试项目和 `--max-steps N+1` 做一轮检查，并显式加 `--resume-allow-source-change protocol.py`。此测试会产生一次优化器更新；若后续决定使用其保存点，需保留它的父目录和恢复记录，否则正式实验仍从原来的 N 步重跑。恢复后的成功率不要求与历史单轮完全相同，应重点核对格式误判消失、任务确实推进以及实际日志。

## 6. 在同一个评测入口评测 Base / GRPO / GiGPO

固定 `valid_seen=140`、`valid_unseen=134`，每个游戏一次 rollout，temperature=0.01，评测 seed=42。不要因为训练 seed 改变而同步改变评测 seed。

Base 只需评一次：

```bash
uv run --extra alfworld python experiments/gigpo/eval.py \
  --base-model Qwen/Qwen3.5-4B --split all --games-per-batch 16 \
  --max-episode-steps 50 --max-trajectory-tokens 12000 \
  --max-assistant-tokens 2048 --temperature 0.01 --top-p 1.0 --seed 42 \
  --output experiments/gigpo/eval_results/base.jsonl --swanlab-mode disabled
```

评测两种算法的预算终点。沿用上一节的 `TRAIN_STEPS` 和 `EXPERIMENT_SEED`；若更换终端，先重新设置它们和 `ALFWORLD_DATA`。

```bash
for algorithm in grpo gigpo; do
  uv run --extra alfworld python experiments/gigpo/eval.py \
    --base-model Qwen/Qwen3.5-4B \
    --checkpoint-manifest "experiments/gigpo/outputs/${algorithm}-s${EXPERIMENT_SEED}/run.json" \
    --checkpoint-step "$TRAIN_STEPS" \
    --split all --games-per-batch 16 \
    --max-episode-steps 50 --max-trajectory-tokens 12000 \
    --max-assistant-tokens 2048 --temperature 0.01 --top-p 1.0 --seed 42 \
    --output "experiments/gigpo/eval_results/${algorithm}-s${EXPERIMENT_SEED}-step${TRAIN_STEPS}.jsonl" \
    --swanlab-mode disabled || break
done
```

脚本自动从 `run.json` 读取实际 sampler weights 路径，不需要手动替换虚构的 `RUN_ID`。也可以直接传 `--model-path 'trio://实际路径'`，但不能同时传 manifest。输出 JSONL 必须包含末尾 summary 才算完整；中断输出不能拿去算完整成功率。默认拒绝覆盖，必要时显式加 `--overwrite-output`。

若希望与网页相同地观察 Step 40/80，分别对两种算法重复以上评测，修改 `--checkpoint-step` 与输出文件名。不要只给某一种算法挑最好的 checkpoint；主结果使用预先选定的同一终点。

## 7. 配对分析、表格和绘图

```bash
uv run python experiments/gigpo/analysis.py \
  --inputs \
    Base=experiments/gigpo/eval_results/base.jsonl \
    "GRPO=experiments/gigpo/eval_results/grpo-s${EXPERIMENT_SEED}-step${TRAIN_STEPS}.jsonl" \
    "GiGPO=experiments/gigpo/eval_results/gigpo-s${EXPERIMENT_SEED}-step${TRAIN_STEPS}.jsonl" \
  --reference GRPO \
  --runs \
    "GRPO=experiments/gigpo/outputs/grpo-s${EXPERIMENT_SEED}/run.json" \
    "GiGPO=experiments/gigpo/outputs/gigpo-s${EXPERIMENT_SEED}/run.json" \
  --output-dir "experiments/gigpo/outputs/analysis-s${EXPERIMENT_SEED}-step${TRAIN_STEPS}" \
  --figure "experiments/gigpo/images/evaluation-s${EXPERIMENT_SEED}-step${TRAIN_STEPS}.png"
```

分析会检查游戏 ID、数据指纹、评测参数和实现是否一致；也会检查成对训练的预算、模型、seed、实现版本和数据顺序，并确认评测权重属于提供的训练记录、两组 checkpoint 位于同一迭代。如果评测 Step 40，资源计数只累加到 Step 40。输出包括：

- seen / unseen / 全部游戏的成功率，以及六类任务的分项指标；总体按游戏数加权。
- 平均奖励、交互步数、非法动作数、格式正确率、截断率。
- GiGPO 相对 GRPO 的成功率差、新增成功/失去成功数，以及按相同游戏配对 bootstrap 的 95% 区间。
- 实际训练资源计数。`actual_cost_yuan` 默认为 `null`，每次复现的费用请以自己的 PyTRIO 账单为准。本次实验的账单汇总见[章节正文](./readme.md)。
- CSV、JSON 和成功率图。

单 seed 的配对区间只反映这批评测游戏的抽样波动，不能代表训练随机性。预算允许时，用训练 seed 42/43/44 各做一对，分别生成报告后汇总均值与标准差；报告全部 seed，不挑最好的一次。每增加一个 seed 都会增加两次完整训练及对应评测。

历史网页中的 52.92%/56.93% 只作背景，不能替代本次匹配条件下重跑的 GRPO。若必须读取旧 `experiments/alfworld/eval.py` 的 JSONL，可显式加 `--allow-legacy-metadata`；报告会标记元数据未验证，仍要求相同游戏 ID 和初始任务，不能据此声称严格对照。

## 8. 可选消融（主结果完成后再做）

1. `--algorithm gigpo --step-weight 0`：应退化为本章 GRPO；已有离线精确检查，通常不必为此额外付费跑满预算。
2. `--gamma 1.0`：观察微观信号是否依赖折扣带来的效率偏好。
3. `--anchor-mode observation_actions`：测试更保守的可观测状态分组。

每个付费消融都使用新的输出目录，并保留与主实验相同的其余预算。以上不是默认启动的额外训练。

## 9. 文件与来源

`data.py` 复用原筛选与顺序逻辑；`environment.py` 保持原实现；`protocol.py` 额外兼容采样文本末尾的单个 `<|im_end|>`；`reward.py` 拆出共同奖励；`rollout.py` 增加步骤字段和保留全局种子的分批采样；`advantages.py` 计算两层优势；`train.py` 将每步优势映射到 tokens，整批统一更新；`disk_log.py` 在不读取历史记录的情况下写入单文件 JSON 日志；`eval.py` 共用评测并记录元数据；`analysis.py` 验证可比性并分析；`experiment.py` 保存指纹与权重清单。

- 原实验：[ALFWorld 章节](https://datawhalechina.github.io/agentic-rl-lab/experiments/alfworld/)。源代码快照：`bbab8c98761b5e9e5d57f4b4bb899c16dcec0034`。
- 算法：[GiGPO 论文](https://arxiv.org/abs/2505.10978)。
- 官方参考：[core_gigpo.py](https://github.com/langfengQ/verl-agent/blob/20bd331bdbc9026a5668e11362178e10ab7400c8/gigpo/core_gigpo.py)、[ALFWorld anchor](https://github.com/langfengQ/verl-agent/blob/20bd331bdbc9026a5668e11362178e10ab7400c8/agent_system/environments/env_manager.py)、[官方配置](https://github.com/langfengQ/verl-agent/blob/20bd331bdbc9026a5668e11362178e10ab7400c8/examples/gigpo_trainer/run_alfworld.sh)。

正文的结果图对应本次实验的汇总统计。可在仓库根目录运行 `uv run --extra alfworld python experiments/gigpo/images/plot_report.py` 重绘，需安装可用的中文字体。要分析新实验的输出，请使用第 7 节的 `analysis.py`。
