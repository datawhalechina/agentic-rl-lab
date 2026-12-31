# GiGPO

> 想直接运行 GiGPO 实验？按[快速启动指南](./start.md)依次完成环境安装、平台登录、数据准备、训练和评测。

> **代码与复现资源**
>
> - [本章完整代码（experiments/gigpo）](./) · [训练入口](./train.py) · [优势计算](./advantages.py) · [评测入口](./eval.py) · [结果分析](./analysis.py)
> - GiGPO 论文 [Group-in-Group Policy Optimization for LLM Agent Training](https://arxiv.org/abs/2505.10978)
> - 论文作者的实现 [langfengQ/verl-agent](https://github.com/langfengQ/verl-agent)
> - SwanLab 实验记录 · [初次训练（含第 20、40、60、80 步 checkpoint）](https://swanlab.cn/@Rellwww/agentic-rl-lab-gigpo/runs/rgwgi9a8/chart) · [从第 100 步续训](https://swanlab.cn/@Rellwww/agentic-rl-lab-gigpo/runs/46dpx179/chart) · [checkpoint 评测](https://swanlab.cn/@Rellwww/agentic-rl-lab-gigpo-eval)
> - [PyTRIO 文档](https://docs.pytrio.com/guide/get-started/what-is-pytrio)

众所周知，GRPO 作为一个现象级的算法，其标志性的创新点在于采用组内奖励归一化，进而可以省去对价值函数的估计。然而其遗留的一个重大问题是，对结果奖励任务（比如数学推理、多轮搜索等 agent 任务），其 advantage 信号无法做到对回答内 token 的差异化。这也是 agentic RL 中要解决的一个中心问题：信用分配（credit assignment）。对于多轮 agent 任务，GiGPO 是解决这一问题的一次经典尝试，其本质是对不同动作的 Q value 也采用类似组内优势估计的方法。

## 结论放在前面

本次实验基于 PyTRIO，沿用 Agentic RL Lab 原 ALFWorld 章节的实验设置，使用 Qwen3.5-4B 复现了 GiGPO 算法。我们主要关心两个问题：在不增加额外采样的情况下，GiGPO 能够从已有轨迹中获得多少额外的训练信号？这些信号能否帮助模型更好地完成多轮交互任务？

实验得到以下几个有意思的结果。

- **GiGPO 在较少训练步数下表现出了较好的任务完成能力。** 第 40 步的总体成功率达到 **58.76%**，高于原章节 GRPO 在第 40 步的 54.74%，也超过了其第 80 步的 56.93%。但继续训练至第 80 步后，GiGPO 的成功率为 57.66%，两者之间的差距有所缩小。
- **同一批采样轨迹能够提供大量额外的步骤级训练信号。** 前 80 轮训练共采样 5,120 条轨迹，包含 109,511 个环境交互步骤。在没有增加额外 rollout 的情况下，**87.15% 的交互步骤获得了非零微观优势**。其中还有 149 条轨迹，在仅计算 GRPO 式宏观优势时训练信号为零，加入微观优势后重新获得了训练信号。
- **Reward 的提升并不完全来自任务成功率的提高。** 第 80 步时，相比历史 GRPO，GiGPO 的平均 reward 提升中约 82.14% 来自非法动作的减少，17.86% 来自额外完成的任务。
- **长上下文仍然是 Agent 多轮交互中值得关注的问题。** 在四个 checkpoint 的评测中，约 98% 的失败轨迹最终因耗尽 12,000 tokens 的上下文预算而终止。如何有效管理交互历史，可能是进一步提升任务成功率的方向之一。

需要说明的是，本次实验仅使用一个训练 seed，GRPO 对照数据来自原 ALFWorld 章节的公开实验。因此，以上结果只是为 GiGPO 的数据利用能力和训练效果提供了初步证据。

## GiGPO 是什么

GiGPO 对应论文的全称是 Group-in-Group Policy Optimization for LLM Agent Training。从名字可以看出其主要的着眼点是 LLM agent 任务，其特点是过程中与外部环境进行多轮交互。传统的单轮 CoT 推理生成任务并非该工作适合的情况，原因稍后会提到。

我们知道，GRPO 的目标函数（不计 KL regularization）是：

$$
J_{\mathrm{GRPO}}(\theta)
=
\mathbb{E}_{x\sim\mathcal{D},\,\{y_i\}_{i=1}^{G}\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid x)}
\left[
\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}
\min\left(
\rho_{i,t}(\theta)\hat A_{i,t},
\operatorname{clip}\left(\rho_{i,t}(\theta),1-\epsilon,1+\epsilon\right)\hat A_{i,t}
\right)
\right]
$$

其中，

$$
\rho_{i,t}(\theta)
=
\frac{\pi_\theta(y_{i,t}\mid x,y_{i,<t})}
{\pi_{\theta_{\mathrm{old}}}(y_{i,t}\mid x,y_{i,<t})}
$$

为新旧策略的概率比。在结果奖励的任务中，同一回答所有 token 的 advantage 是：

$$
\hat A_{i,t}=\hat A_i
=
\frac{R_i-\operatorname{mean}(R_1,\ldots,R_G)}
{\operatorname{std}(R_1,\ldots,R_G)+\epsilon}
$$

这种对所有动作一视同仁的 advantage 在 agent 任务中有很大的坏处。比如，在 ALFWorld 中的“把杯子洗干净并放到指定桌子上”这个任务里，假设我们获得了两条 rollout：

- **轨迹 A**：找到杯子 → 反复查看无关柜子 → 清洗杯子 → 放到指定桌子上，成功。
- **轨迹 B**：找到杯子 → 清洗杯子 → 放到了错误的位置，失败。

将 GRPO 按完整交互轨迹使用时，轨迹 A 的所有动作共享正优势，因此“反复查看无关柜子”这样的无效操作也能获得正向学习信号。轨迹 B 所有动作共享负优势，因此“找到杯子”“清洗杯子”这些有效操作也受到负向更新信号的影响。这不是我们想看到的情况。

如何解决这一问题呢？注意到 GRPO 版本 advantage 的方向性主要体现的是整条轨迹相对于同组其他轨迹的表现。这一信号在训练中肯定是有价值的，所以应该保留。在此基础上，我们希望进一步区分各个动作的贡献：在相同状态下，这次行动带来的后续回报是否优于其他行动？

传统 actor–critic 方法可以通过学习价值函数来构造这样的局部优势，但需要额外训练 critic。GiGPO 希望保持 GRPO 不依赖 critic 的特点。这里作者有一个巧妙的观察：同一任务采样出的多条轨迹经常经过相同的状态。例如，几次购物尝试都到达同一个商品列表页，或者一次尝试绕路后又回到这个页面。作者把这些轨迹从到达这个页面之后所有的路径和结果收集起来作为一组采样，然后再次使用类似 GRPO 的组内相对估计方法。

具体来说，对具有 $T$ 步的一条轨迹中第 $t$ 步的环境状态 $s$ 和动作 $a$，先计算动作的 return：

$$
G_{i,t}=\sum_{k=t}^{T}\gamma^{k-t}r_{i,k}
$$

然后考虑在同一任务下所有轨迹 $\{J_i\}_{i=1}^{G}$，记录每一次到达 $s$ 是在第几条轨迹的第几步，生成一个集合：

$$
\mathcal I(s)=\{(j,u):s_{j,u}=s\}
$$

计算构造的局部优势：

$$
A_{i,t}^{s}
=
G_{i,t}-\operatorname{mean}_{(j,u)\in\mathcal I(s)}G_{j,u}
$$

将局部优势通过一个不小于 0 的超参数加权之后，再和没有除掉标准差的 $\hat A_{i,t}$（用 $A_{i,t}$ 表示）相加，得到最终可以细化到轨迹中每个环境状态的 advantage：

$$
A_{i,t}^{\mathrm{GiGPO}}=A_{i,t}+\omega A_{i,t}^{s}
$$

论文中主要实验设定 $\omega=1$。在针对 WebShop 的超参敏感性实验中，$\omega=0.8$ 表现最好，0.4–1.2 内相对稳健，过大则会降低性能。此外，论文同时对没有标准化的 $A_{i,t}^{\mathrm{GiGPO}}$ 和分别将两个部分 $A_{i,t}$、$A_{i,t}^{s}$ 标准化之后的 advantage 进行了比较，发现其表现取决于任务集。该设计对过程奖励或结果奖励任务同样适用，只需要改变对 $G_{i,t}$ 的计算。原文主要对 WebShop 和 ALFWorld 任务进行了实验，结果如下。

| 成功率 | GRPO | GiGPO | 提升（百分点） |
| --- | --- | --- | --- |
| ALFWorld | 77.6% | 90.2% | 12.6 |
| WebShop | 66.1% | 75.2% | 9.1 |

从上文我们可以看出来，该方法的好处是在细化奖励的信用分配的同时不用采集更多的数据，复用已经获得的分组采样即可。但需要注意的是，方法的有效性依赖于如何定义和匹配用于分组的状态。这里需要区分 LLM 的完整决策上下文与 GiGPO 用于分组的 anchor 状态两个概念。前者可以包含任务描述、当前观测和历史交互；后者即为当前 agent 所处的环境状态，不要求 LLM 的历史上下文相同。不同轨迹即使经过不同的历史路径，也可能因为到达同一个页面或场景而被归入同一组。对于纯文本的单轮 CoT 生成，如果将状态定义为完整 token 前缀，那么两条推理轨迹一旦分叉，之后通常就无法重新匹配。相比之下，多轮 Agent 任务往往提供明确的外部观测，更容易识别重复出现的中间环境状态，因此更适合发挥 GiGPO 的作用。

不过，相同的当前观测并不一定意味着相同的决策条件，历史中可能包含影响下一步行动的重要信息。如果 anchor 忽略了这些信息，组内比较就可能混合不同的决策情境。GiGPO 的模型输入可以包含历史，但 anchor 分组没有考虑历史差异带来的影响，这是该工作的局限。

## 复现实验设置

讲完算法，再看它放进真实的 Agent 交互循环后会发生什么。这次选择的是本仓库已经跑通的 ALFWorld 文字环境：模型接收任务、当前 observation 和可用动作列表，调用 `alfworld_step(action)`，由环境返回执行结果。

我想观察两个问题：一是在保留完整交互历史的情况下，同一个游戏的不同轨迹能否提供足够多的 observation 匹配，让微观优势真正产生信号；二是在原有 GRPO 配方上加入这部分信号后，固定评测集上的表现会怎样变化。

本文沿用 Agentic RL Lab 的 ALFWorld 实验设置来复现 GiGPO 算法。模型、执行框架、上下文组织和训练预算与原论文不同。本次运行了 GiGPO 训练，并完成了第 20、40、60、80 步 checkpoint 的评测。40 步的总体成功率最高，为 **58.76%**；80 步为 **57.66%**。后文会把结果与原 ALFWorld 章节的公开成绩放在一起看，也会展开分析哪些任务成功、哪些轨迹停在什么地方。

### 1. 沿用 ALFWorld 的训练配方

环境在家里 Windows 11 主机的 WSL2 中运行，模型采样、LoRA 更新和 checkpoint 保存由 PyTRIO 完成。这里使用 TextWorld 文字环境，没有运行 ALFWorld 的 AI2-THOR 三维环境。

| 项目 | 本次实跑配置 |
| --- | --- |
| 基座模型 | `Qwen/Qwen3.5-4B` |
| 可训练参数 | LoRA，rank 32 |
| 每次外层迭代 | 8 个游戏，每个游戏 8 条轨迹，共 64 条 |
| 本地采样调度 | `rollout_games_per_chunk=1`；每次处理 1 个游戏的 8 条轨迹，累计 64 条后统一更新 |
| 单条轨迹上限 | 50 次环境交互、12,000 tokens 的完整上下文 |
| 每次 assistant 生成上限 | 2,048 tokens，同时受剩余上下文预算限制 |
| 训练采样 | `temperature=1.0`，`top_p=1.0` |
| 模型上下文 | 保留完整交互历史，提供当前可用动作列表 |
| 轨迹奖励 | 成功为 1，失败为 0，每次非法动作扣 0.1 |
| 宏观优势 | 同一游戏的轨迹奖励减组内均值，不除标准差 |
| 微观优势 | 同一观察分组内，折扣回报减组内均值，不除标准差 |
| GiGPO 参数 | `gamma=0.95`，`step_weight=1.0`，`anchor_mode=observation` |
| 优化 | PPO clip 0.8/1.2；Adam，学习率 `1e-6`，β 为 0.9/0.95 |
| 其他优化参数 | `weight_decay=0`，`grad_clip_norm=1`，不增加额外 KL 项 |
| 训练 seed | 42 |
| 保存间隔 | 每 20 次外层迭代保存训练状态和 sampler weights |
| 额外模型或采样 | 无 critic、无 LLM judge，不为微观优势增加 rollout |

这里采用不除标准差的 GiGPO 变体，使宏观优势与原 ALFWorld 章节保持相同的计算方式。实验实际训练任务的目标是 **200 轮采样训练**。训练完成第 103 轮后，PyTRIO SDK 在为采样任务续期时返回 HTTP 409（资源状态冲突），训练中断。从第 100 轮 checkpoint 恢复后，实际训练完成至第 163 轮，再次因同类续期错误中断。最后成功保存的 checkpoint 为第 160 轮。

本文的主要评测结果使用第一次运行保存的 20、40、60、80 步权重；这四个 checkpoint 都在续训之前产生。为了与原 ALFWorld 文章展示的预算对应，后文涉及数据利用和训练耗时的主统计范围均为**前 80 轮**，即 `80 轮 × 每轮 8 个游戏 × 每个游戏 8 条轨迹 = 5,120 条轨迹`。

### 2. 采样规则

数据发现和筛选沿用原章节：从 `game.tw-pddl` 及相邻的 `traj_data.json` 读取游戏，只保留可求解且属于六种支持任务的实例。

| Split | 可用游戏数 | 本次用途 |
| --- | ---: | --- |
| `train` | 3,553 | 按 seed 42 固定打乱顺序，顺序取训练批次 |
| `valid_seen` | 140 | 评测训练集所覆盖的房间场景，具体任务实例不同 |
| `valid_unseen` | 134 | 评测训练集未覆盖的房间场景 |

训练前使用固定随机种子 42 打乱 3,553 个游戏，再按顺序每轮取 8 个。逐轮游戏 ID 记录确认，前 80 轮共覆盖 640 个不同游戏。

`run.json` 保存配置、数据指纹和 checkpoint 清单；`metrics.jsonl` 保存每轮游戏 ID 和指标；`rollout_samples.json` 与 `training_trace.json` 分别保留实际交互内容和优势计算过程。

### 3. 评测规则

四个 checkpoint 均评测全部 140 个 seen 游戏和 134 个 unseen 游戏，每个游戏采样一条轨迹。评测使用 `temperature=0.01`、`top_p=1.0`、`seed=42`，每批 16 个游戏；50 次交互、12,000 tokens 和每次生成最多 2,048 tokens 的限制与训练一致。

由于成本限制，本次没有另外完成一条相同实现下的 GRPO 对照训练，也没有重新评测 Base Model，文中的 GRPO 和 Base 数字均来自[原 ALFWorld 章节](https://datawhalechina.github.io/agentic-rl-lab/experiments/alfworld/)，作为历史参考。原章节未公布完整的逐轮游戏顺序，运行时间和采样调度也可能不同，因此无法把两次实验的差异全部归因于算法。

## 代码实现

这次实现把主要改动集中在优势计算上。原来的任务发现、工具交互、成功判定和奖励含义继续保留，GRPO 与 GiGPO 共用 `train.py`，通过 `--algorithm grpo` 或 `--algorithm gigpo` 切换。

一次训练迭代的流程如下：

![GiGPO 单轮训练流程：同一批 64 条轨迹分别计算宏观和微观优势，合成后赋给 assistant tokens，再进行参数更新](./images/training_flow.png)

*图 1：两层优势使用同一批采样结果。微观优势分支增加的是步骤之间的比较，不需要额外生成轨迹。*

### 1. 每个文件分别负责什么

| 文件 | 在本章中负责什么 |
| --- | --- |
| [`prepare_data.py`](./prepare_data.py)、[`data.py`](./data.py) | 准备数据、发现游戏、固定顺序并记录数据清单 |
| [`environment.py`](./environment.py) | 创建同游戏的独立 TextWorld 环境，执行动作并读取完成状态 |
| [`protocol.py`](./protocol.py) | 定义工具格式、解析模型输出、追加 observation 和下一轮 prompt |
| [`rollout.py`](./rollout.py) | 运行多轮交互，保存每一步的真实 tokens、old logprob 和环境反馈 |
| [`reward.py`](./reward.py) | 计算统一的轨迹奖励、每步奖励及折扣回报 |
| [`advantages.py`](./advantages.py) | 在同游戏组内计算两层优势及分组诊断指标 |
| [`train.py`](./train.py)、[`training_trace.py`](./training_trace.py) | 构造训练数据、执行更新，并记录哪些轨迹被选入训练 |
| [`eval.py`](./eval.py)、[`analysis.py`](./analysis.py) | 固定规则评测，校验结果是否可比，统计成功率与配对差异 |
| [`experiment.py`](./experiment.py)、[`resume.py`](./resume.py) | 保存实验指纹与权重清单，检查恢复训练时的配置和游戏位置 |

所有脚本从仓库根目录运行。安装、登录、数据准备、训练和评测的完整命令放在 [start.md](./start.md)。

沿用前面“把杯子洗干净并放到指定桌子上”的例子。假设同一个游戏的 8 次尝试都成功了，也都没有非法动作。只看最终得分，8 条轨迹都是 1 分。可有的尝试拿着杯子到了水池就开始洗，有的却多绕了两步。**这两种走法在训练时能得到不同的评价吗？**

先看这次实验怎样调用 [`assign_advantages()`](./advantages.py#L53-L56)。下面五段代码沿着一次训练迭代的顺序展开，省略了部分参数检查和日志统计。

```python
assign_advantages(
    trajectories,
    algorithm="gigpo",
    gamma=0.95,
    step_weight=1.0,
    anchor_mode="observation",
)
```

### 2. 从每步奖励算出折扣回报

站在水池旁，模型还要洗杯子、走到桌边、放下杯子。最后一步才拿到的 1 分，怎么传回洗杯子这一步？
[`assign_rewards()`](./reward.py#L10-L24) 先把奖励记在动作发生的那一步。每次非法动作扣 0.1 分，成功时在最后一步加 1 分。直接把各步奖励相加，就得到整条轨迹的得分。要知道**从某一步开始，往后能拿到多少分**，[`discounted_returns()`](./reward.py#L27-L36) 会从最后一步倒着算。

```python
def discounted_returns(rewards: list[float], gamma: float) -> list[float]:
    returns = [0.0] * len(rewards)
    future = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        future = float(rewards[index]) + gamma * future
        returns[index] = future
    return returns
```

每往前推一步，就把下一步的回报乘以 $\gamma$，再加上当前动作的奖励，即 $G_t = r_t + \gamma G_{t+1}$。后续的成功奖励和非法动作惩罚都参与折扣。

假设轨迹 A 到达水池后还剩三个动作，奖励依次是 `[0, 0, 1]`。取 $\gamma = 0.95$，放下杯子这一步的回报是 1，走到桌边是 0.95，洗杯子就是 $0.95^2 = 0.9025$。轨迹 B 到达水池后多绕了两步，奖励依次是 `[0, 0, 0, 0, 1]`，所以它在水池旁这一步的回报是 $0.95^4 \approx 0.8145$。

### 3. 计算轨迹级宏观优势

先把视角拉回整局游戏。[`advantages.py`](./advantages.py#L79-L89) 用 `group_id` 把同一个游戏的 8 次尝试放在一起，算出平均得分，再用每条轨迹的得分减去这个平均值。

```python
groups: dict[str, list[Any]] = defaultdict(list)
for trajectory in trajectories:
    groups[trajectory.group_id].append(trajectory)

anchors: dict[Any, list[tuple[int, Any]]] = defaultdict(list)
for group_id, group in groups.items():
    mean_reward = sum(item.reward for item in group) / len(group)
    for branch, trajectory in enumerate(group):
        trajectory.advantage = float(trajectory.reward - mean_reward)
```

这一步沿用原 ALFWorld 章节的 GRPO 实现，只减均值，不除以标准差。例子里 8 条轨迹都得了 1 分，所以每条轨迹的宏观优势都是 `1 − 1 = 0`。单看这个数，模型分不出哪条路更快。

### 4. 按动作前的 observation 分组

接下来只看水池旁的那次决策。假设 A 在第 3 步、B 在第 7 步看到了完全相同的水池描述。即使两条轨迹走到这里的过程不同，GiGPO 也会把这两步放进同一个组。

上一段代码创建了两个字典。`groups` 按游戏收集整条轨迹，`anchors` 按游戏和观察收集单个步骤。下面这段 [分组代码](./advantages.py#L90-L99) 紧接在 `trajectory.advantage` 赋值之后，`branch` 标记这个步骤来自第几次尝试。

```python
returns = discounted_returns([step.reward for step in trajectory.steps], gamma)
for step, value in zip(trajectory.steps, returns, strict=True):
    step.discounted_return = value
    step.micro_advantage = 0.0
    step.advantage = trajectory.advantage
    anchors[(group_id, anchor_key(step, anchor_mode))].append((branch, step))
```

本次设置为 `anchor_mode="observation"`，所以 [`anchor_key()`](./advantages.py#L39-L49) 返回动作执行前的原始 `step.observation`。分组时要同时满足两个条件，**属于同一个游戏组，且观察文本完全一致**。仅仅都站在水池旁，如果环境给出的文字不同，也会分到不同组。

同一条轨迹两次看到相同的文字，两次都会保留。所有匹配点都来自已经采到的轨迹，无需从水池旁重新启动环境做额外采样。

### 5. 计算微观优势，合成每一步的训练信号

现在可以回答开头的问题了。[`advantages.py`](./advantages.py#L105-L119) 先算出同组所有匹配点的平均折扣回报，**当前这一步也算在平均值里**。再看每一步比平均值高多少或低多少。

```python
for members in anchors.values():
    size = len(members)
    mean_return = sum(step.discounted_return for _, step in members) / size
    for _, step in members:
        micro = step.discounted_return - mean_return
        if algorithm == "gigpo":
            step.micro_advantage = micro
            step.advantage += step_weight * micro
```

假设只有 A 和 B 的这两步匹配，组内平均回报约为 `(0.9025 + 0.8145) / 2 = 0.8585`。本次实验中 `step_weight` 对应公式里的 $\omega$，取值为 1。

| 水池旁的决策 | 折扣回报 | 宏观优势 | 微观优势 | 合成优势 |
| --- | ---: | ---: | ---: | ---: |
| A 的第 3 步，直接洗杯子 | 0.9025 | 0 | +0.0440 | +0.0440 |
| B 的第 7 步，先绕了两步 | 0.8145 | 0 | −0.0440 | −0.0440 |

两条轨迹最终都完成了任务。切换到 `grpo` 时，这两步都保留宏观优势 0。切换到 `gigpo` 时，模型在水池旁做出的两个决定就得到了方向相反的训练信号。

如果某组只有一个匹配点，组内均值就等于它自己的回报，微观优势自然为 0。即使组里有多个匹配点，某一步的回报恰好等于均值，它的微观优势也为 0。这就是后面图 5 分开统计“有匹配”和“微观优势非零”的原因。

### 6. 将步骤优势分配给模型生成的 token

模型一次输出的工具调用通常由多个 token 组成。假设 A 在水池旁生成的整段工具调用有 30 个 token，那么这 30 个 token 都会分到这一步的合成优势，约为 +0.0440。环境随后返回的文字会留在上下文里，对应的优势为 0。

[`build_trajectory_datum()`](./train.py#L330-L347) 用 `delta_environment` 表示本轮新增的上下文。第一轮包含系统提示和用户任务，后续轮次包含工具反馈等内容。代码按相同的顺序写入 token、采样时的对数概率和优势。

```python
full_tokens.extend(delta_environment)
old_logprobs_by_token.extend([0.0] * len(delta_environment))
advantages_by_token.extend([0.0] * len(delta_environment))

full_tokens.extend(step.completion_tokens)
old_logprobs_by_token.extend(step.logprobs)
advantages_by_token.extend(
    [step.advantage] * len(step.completion_tokens)
)
```

`build_next_prompt()` 在上一轮真实 prompt tokens 和 completion tokens 后追加工具反馈，保留历史 assistant 输出的原始 token 序列。这样，训练时每个生成 token 都能对上采样时记录的 old logprob 和所属步骤的优势。同一批轨迹计算完两层优势后，训练脚本统一构造训练数据，每轮至多进行一次反向传播和一次参数更新。

### 7. 恢复训练时遇到的协议问题

第一次从第 100 步 checkpoint 恢复训练时，我们发现工具调用的格式通过率从初次训练的平均 92.41% 骤降至 0.02%。检查采样记录后发现，部分模型输出在 `</tool_call>` 后额外包含了消息结束标记 `<|im_end|>`，导致原有解析规则将正常的工具调用误判为格式错误，并施加非法动作惩罚。为此，我们修改了 `parse_assistant()` 的解析规则，允许工具调用末尾携带该结束标记，随后从第 100 步 checkpoint 重新训练。修复后，工具调用格式通过率恢复至平均 92.61%。

这个经历说明，工具协议也是强化学习实验重要的一部分：解析错误会改变奖励，奖励错误会继续影响模型更新。本章四个被评测 checkpoint 都来自第 100 步之前，后续评测统一使用修复后的解析器。

## 本次实验结果与分析

### 1. 成功率在 40 步达到本次观测的最高值

每个 checkpoint 都覆盖同一份 274 个评测游戏。总体成功率按成功局数除以 274 计算，不能把 seen 与 unseen 的百分比直接取平均，因为两个集合的大小不同。

![GiGPO checkpoint 评测：20、40、60、80 步总体成功率依次为 55.11%、58.76%、55.47%、57.66%，同时展示 seen/unseen、reward 和非法动作变化](./images/checkpoint_evaluation.png)

*图 2：固定评测集上的四个 checkpoint。*

第 40 步的 checkpoint 比 80 步多成功 3 局，比 60 步多成功 9 局。这里的“40 步最好”指的是本次已经评测的四个 checkpoint 中观察到的最高值，不能据此确认它稳定优于 80 步。

### 2. 与原 ALFWorld 的 GRPO 结果放在一起看

原文公开的 Base 总成功率为 52.92%，GRPO 在 40、80 步分别为 54.74%、56.93%。本次没有重新运行 Base，这些数字保留为历史参考。[数据来源：原 ALFWorld 章节](https://datawhalechina.github.io/agentic-rl-lab/experiments/alfworld/)

![历史 GRPO 与本次 GiGPO 对比：40 步成功率相差 4.01 个百分点，80 步相差 0.73 个百分点；右图比较平均 reward](./images/historical_grpo_comparison.png)

*图 3：历史参考与本次实测的对照。柱状图均从零起显示，图中明确区分历史 GRPO 与本次 GiGPO。*

差异按成功局数计算。第 40 步时，GiGPO 比历史 GRPO 多成功 11 局，成功率相差约 4.01 个百分点（`11 / 274 ≈ 4.01%`）。

![GiGPO 第 20、40、60、80 步的 Seen 成功率依次为 53.57%、59.29%、55.71%、58.57%，Unseen 成功率依次为 56.72%、58.21%、55.22%、56.72%。图中同时展示第 40、80 步的历史 GRPO 对照。](./images/historical_grpo_by_split.png)

*图 4：蓝色菱形表示本次 GiGPO，橙色圆点表示历史 GRPO。原章节只公布了第 40、80 步的 GRPO 评测结果，因此第 20、60 步只展示 GiGPO 的实测成功率。*

40 步的 seen 和 unseen 都高于历史 GRPO。80 步则出现了不同方向：seen 为 58.57%，高于历史 GRPO 的 55.00%；unseen 为 56.72%，低于历史 GRPO 的 58.96%。

第 80 步时，GiGPO 的平均 reward 比历史 GRPO 高约 0.0409 分。把这部分差距拆开看，**约 82.14% 来自非法动作减少，17.86% 来自多完成的任务**。

### 3. 同一批轨迹，究竟提供了多少微观信号？

我们要探究一个关键的问题：GiGPO 虽然在算法上设计了微观优势，但在实际训练中，有多少步骤真的用上了这个机制？

一个步骤要获得非零微观优势，需要同时满足两个条件。

1. 同一游戏组内，还有其他步骤看到了完全相同的 observation。
2. 当前步骤的折扣回报与所有匹配点的平均回报不同，即

$$
G_{i,t}-\operatorname{mean}_{(j,u)\in\mathcal I(s)}G_{j,u}\ne 0
$$

前 80 轮共采样 5,120 条轨迹，产生 109,511 个交互步骤。图 5 分别按步骤和轨迹统计。

![前 80 轮微观优势覆盖率：92.18% 的步骤有观察匹配，91.23% 跨轨迹匹配，87.15% 微观优势非零；5,120 条轨迹均获得微观信号](./images/micro_advantage_coverage.png)

*图 5：按全部步骤加权汇总的信号覆盖率，以及获得信号的轨迹比例。*

**按步骤看**，92.18% 的步骤能找到相同的 observation，91.23% 的步骤能匹配到其他轨迹中的步骤，87.15% 的步骤获得了非零微观优势。这三个比例的分母都是 109,511，统计范围有重叠。

**按轨迹看**，5,120 条轨迹都至少有一步微观优势非零。同一个游戏的不同尝试通常会看到相同的初始 observation。排除这个天然容易匹配的首步后，仍有 5,113 条轨迹获得了微观信号。若只统计非首步的交互步骤，非零微观优势的比例为 **90,319 / 104,391 = 86.52%**。这里将绝对值大于 `1e-12` 的微观优势计为非零。

值得注意的是，其中有 149 条轨迹提供了一个很直观的例子。对已经采到的同一批数据，如果只使用 GRPO 式的宏观优势，它们的优势为零；GiGPO 根据中间步骤的折扣回报差异，又为它们提供了训练信号。

这些比例反映了微观优势的覆盖范围，不能直接换算成节省的训练数据量。

### 4. 不同家务任务，变化方向并不一致

把 unseen 拆成六类任务后，可以看到总成功率背后的差异。下图保留成功局数和每类任务的游戏数，避免小样本上的百分比变化显得过于夸张。

![Unseen 六类任务成功率对比：从 40 到 80 步，简单放置、灯光查看和清洗各增加一局成功，加热减少三局、冷却减少两局，双物体放置不变](./images/unseen_task_results.png)

*图 6：同一批 unseen 游戏在两个 checkpoint 下的结果。*

简单放置任务表现较好，清洗任务仍有较大改进空间。40 到 80 步之间，有的任务多成功一局，加热和冷却任务则分别少成功三局和两局。现有样本量可以描述这种差异，但还不足以把每一类的变化都归结为稳定的能力增长或退化。进一步按相同游戏 ID 配对，274 局中有 144 局在两个 checkpoint 都成功；从 40 到 80 步，17 局由成功变为失败，14 局由失败变为成功，净变化为少成功 3 局。

### 5. 很多失败发生在上下文预算耗尽时

训练配置写着“采样轨迹最多 50 步”，但实际轨迹不一定能走到第 50 步。每次交互都会把新的模型输出、环境反馈和可用动作列表追加到历史，12,000-token 的限制可能更早到达。

![失败轨迹的终止方式：四个 checkpoint 均有约 98% 的失败游戏以上下文预算耗尽结束，每个 checkpoint 另有两局以环境结束但未成功终止](./images/failure_termination.png)

*图 7：每条柱子的总长度是该 checkpoint 的失败游戏数，蓝色部分为 `trajectory_too_long`。百分比的分母是失败游戏，不是全部 274 局。*

`trajectory_too_long` 表示完整上下文预算不足，无法继续生成或追加下一轮 prompt。它不同于单次生成的 2,048-token 限制，也不同于运行耗时太长。

这项统计说明，上下文长度是大部分失败轨迹的**最终终止方式**。它并不能证明只要放宽上下文，任务就会成功：有些轨迹在触及预算之前，已经反复执行无效动作或误判任务完成。第 80 步 unseen 的一条“在台灯下查看书本”轨迹就是例子。模型在第 32 次输出中声称 `The task is complete.`，但没有生成工具调用，环境仍没有判定成功。那次输出结束时上下文还未达到 12,000 tokens，随后轨迹才继续到预算耗尽。这里需要区分模型的口头判断和环境的真实完成条件。另一条“把洗干净的鸡蛋放进微波炉”的失败轨迹，在最后一次生成前已有 11,964 个 prompt tokens，只剩 36 个生成位置。输出写到工具调用中的 `go to countert` 就结束了。这样的不完整工具调用与剩余上下文预算直接相关，不能只看格式错误率就判断模型没有学会工具语法。

### 6. 格式错误与动作不合法要分开看

以第 40 步为例，seen 的工具格式有效率为 91.70%，unseen 为 82.43%；每局平均非法动作分别为 3.14 次和 5.75 次。逐步记录还能把这两类错误分开：

| Step 40 | 工具格式错误 | 格式有效但动作不在可用列表中 | 合计非法动作 |
| --- | ---: | ---: | ---: |
| Seen | 239 | 201 | 440 |
| Unseen | 532 | 239 | 771 |

unseen 的 532 次格式错误中，531 次没有出现 `<tool_call>` 起始标签，1 次出现了未闭合的调用。这些统计是在当前协议规则下得到的；用当前解析器重新解析记录，结果与日志中的格式标记一致。本次看到的问题包括模型输出普通说明、声称任务完成，以及在预算边界处没能完成工具调用。成功率、reward 和格式有效率因此需要一起阅读。它们分别描述任务完成、带惩罚的行为回报和协议遵循情况，任何一个指标都不能独自解释全部变化。

### 7. 各 checkpoint 的评测记录

表中的四个 checkpoint 均来自初次训练。前 80 轮的统计只使用这次训练的日志。

第 20 步的 Seen 结果根据早期运行保存在本地的 140 条逐局记录汇总。该次运行中断，SwanLab 上的早期记录可能缺少最终汇总。Unseen 使用后续完整补测的 134 局。

| Checkpoint | Seen 记录 | Unseen 记录 |
| --- | --- | --- |
| Step 20 | [早期运行](https://swanlab.cn/@Rellwww/agentic-rl-lab-gigpo-eval/runs/ingjpyyr/chart) | [完整补测](https://swanlab.cn/@Rellwww/agentic-rl-lab-gigpo-eval/runs/l2ddmkxw/chart) |
| Step 40 | [Seen](https://swanlab.cn/@Rellwww/agentic-rl-lab-gigpo-eval/runs/034oiook/chart) | [Unseen](https://swanlab.cn/@Rellwww/agentic-rl-lab-gigpo-eval/runs/0dr9sh3y/chart) |
| Step 60 | [Seen](https://swanlab.cn/@Rellwww/agentic-rl-lab-gigpo-eval/runs/t963ll7e/chart) | [Unseen](https://swanlab.cn/@Rellwww/agentic-rl-lab-gigpo-eval/runs/gt40yrza/chart) |
| Step 80 | [Seen](https://swanlab.cn/@Rellwww/agentic-rl-lab-gigpo-eval/runs/vavnryny/chart) | [Unseen](https://swanlab.cn/@Rellwww/agentic-rl-lab-gigpo-eval/runs/gi1f6v5z/chart) |

完整轨迹、分组成员和失败原因来自本地 JSON 日志。

## 训练耗时与成本

长轨迹训练的开销，往往不只在最后那一次参数更新。模型每走一步，都要重新读取任务和不断增长的历史。像做家务时每换一个动作就从头翻一遍操作记录，记录越长，下一步开始前要读的内容也越多。

### 前 80 轮的训练耗时与 token 用量

| 项目 | 日志统计 |
| --- | ---: |
| 外层迭代 / optimizer 更新 | 80 / 80 |
| 实际采样轨迹 | 5,120 条 |
| 环境交互 | 109,511 次 |
| 逻辑 prompt token 总量 | 577,658,629，约 5.78 亿 |
| 生成 token 总量 | 9,591,705，约 959 万 |
| 训练输入序列 token 总量 | 43,091,152 |
| 参与 loss 的 assistant token 总量 | 9,591,705 |
| `time/update_seconds` 累计 | 约 17.56 小时 |
| 平均每轮耗时 | 约 13.17 分钟 |

逻辑 prompt token 总量约为生成 token 的 **60.22 倍**。它统计每次采样请求携带的完整输入，重复历史也会重复计数；这能反映完整历史的输入规模，但不能直接当作实际计费 prefill token。服务端缓存、计费规则和采样调度还会影响真实费用。训练耗时来自每轮计时的累加。

### 正式训练与评测花了多少钱？

按 PyTRIO 账单统计，两次正式训练和四个 checkpoint 的评测共消耗 **¥1,192.35** 的额度，全部由代金券抵扣。上表的耗时只统计前 80 轮，下表的费用覆盖两次正式训练的全部运行时间，已排除前期试跑和调试。

按已完成轮次的 `time/update_seconds` 分别累加，初次训练 103 轮约用 23.06 小时，正式续训 63 轮约用 17.59 小时。两次计时都包含第 101–103 轮，不计两次运行之间的停机时间。

| 项目 | 计费范围 | 金额 |
| --- | --- | ---: |
| 初次训练 | 第 1–103 轮 | ¥753.72 |
| 正式续训 | 从第 100 轮恢复，完成第 101–163 轮 | ¥359.25 |
| **两次正式训练小计** | 含重新执行的第 101–103 轮 | **¥1,112.97** |
| 第 20 步评测 | Seen 早期运行、Unseen 补测 | ¥21.66 |
| 第 40 步评测 | Seen 和 Unseen | ¥19.11 |
| 第 60 步评测 | Seen 和 Unseen | ¥19.78 |
| 第 80 步评测 | Seen 和 Unseen | ¥18.83 |
| **正式评测小计** | **4 个 checkpoint** | **¥79.38** |
| **正式训练与评测合计** | | **¥1,192.35** |

权重存储按天计费。截至 2026 年 12 月 30 日，存储费累计 ¥11.50，其中也包含试跑保存的权重，因此未计入上表。

## 总结

回到前面洗杯子的例子。一次到了水池旁就动手洗，另一次先在厨房里绕了一圈。最后杯子都洗干净了，也都放到了指定的桌子上。两次都拿了 1 分，**光看最后的得分，模型怎么学会少绕这一圈？**

这次，我们让 Qwen3.5-4B 在同一个 ALFWorld 游戏里独立尝试 8 次。GiGPO 先比较这 8 次尝试的最终得分，再把动作前看到相同环境描述的步骤放在一起，比较从那一步开始的折扣回报。这样，即使两次尝试最后打了平手，模型在水池旁做出的决定也能得到不同的评价。

前 80 轮采到的 5,120 条轨迹里，有 149 条的宏观优势为零。把中间的动作拿出来比一比，这 149 条轨迹又都提供了训练信号。整个过程用的还是原来那批轨迹，没让模型多跑一局。

不过，假如两次看到的都是“你站在水池旁”，一次手里拿着杯子，另一次却刚把杯子放回了柜子。你们觉得，这两步还应该放在一起比吗？
