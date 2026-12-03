# 1577 行代码，开启你的第一次 Harness RL 训练！

![](./images/Head.png)

<div align="center">
  <a href="https://github.com/datawhalechina/agentic-rl-lab"><img alt="Agentic RL Lab" src="https://img.shields.io/badge/Datawhale-Agentic%20RL%20Lab-2563eb?style=flat"></a>
  <a href="https://www.zhihu.com/people/feng-qi-xia-pian"><img alt="知乎" src="https://img.shields.io/badge/Zhihu-知乎-4362f6?style=flat"></a>
  <a href="https://www.xiaohongshu.com/user/profile/63c2055e000000002502c58c"><img alt="小红书" src="https://img.shields.io/badge/Rednote-小红书-e93c49?style=flat"></a>
  <a href="https://github.com/datawhalechina/agentic-rl-lab"><img alt="文章访问次数" src="https://komarev.com/ghpvc/?username=KMnO4-zx-agentic-rl-lab-swegym&amp;label=visitors&amp;color=1283c3&amp;style=flat"></a>
</div>

> **代码与复现资源**
>
> - 训练代码和配置 · [Rondo-RL 框架](https://github.com/KMnO4-zx/Rondo-RL) / [SWE-Gym GRPO 示例](https://github.com/KMnO4-zx/Rondo-RL/tree/main/examples/swegym_grpo)
> - 训练数据 · [SkyRL 整理的 293 道 SWE-Gym 任务](https://huggingface.co/datasets/NovaSky-AI/SkyRL-v0-293-data)
> - 实验记录 · [在 SwanLab 查看本次 60 步训练的曲线](https://swanlab.cn/@kmno4/rondo-rl/v1/uwplw4/runs/799fqudc/chart)
> - 参考实现 · [NVIDIA Polar](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server)

我一直都想做一个轻量的 harness RL 训练框架。后来看了 NVIDIA 的 Polar，我就用 PyTRIO 写了 **Rondo-RL**。这次我把 Qwen3.5-4B 接进 Codex，给它一条真实的 GitHub issue 和一个能跑测试的仓库，让它自己动手修，再用补丁的测试成绩做 GRPO 训练。

这里的 harness 就是 Codex 这套负责维护对话、调用工具、把执行结果送回模型的程序。Qwen 决定下一步读哪个文件、改哪行代码，Codex 在 Docker 里替它执行。Rondo 记下每轮模型调用，用测试给最终的补丁打分，再把这次尝试整理成训练样本。采样、反向传播和 LoRA 权重更新都在 PyTRIO 上做，下一轮启动 Codex 时，用的就是刚更新过的权重。

Rondo 是回旋曲，主旋律会一次次回归。我希望模型也能这样训练，它通过 harness 在环境里做一轮轮 rollout，从获得的 reward 中学习，再带着更新后的策略回到环境里，争取下一次做得更好一点。

![训练框架总览图](./images/01-training-loop.svg)

Rondo-RL 核心代码只用了 1577 行代码，相比 verl 和 areal 轻量很多（仅相当于 1%），这意味着 Rondo-RL 极具可读性和可扩展性。你可以用 AI 尽情的修改使其符合你的需求。目前已支持的 Harness 有 Codex、Claude Code、pi、OpenCode 和 DeepSeek Harness。这次训练使用使用 Qwen3.5-4B（256k）配合 codex 进行训练。

## 01 训练任务介绍

训练的题来自 SWE-Gym。我们用的 SkyRL 数据包里有 293 道 Python 仓库修复题。MONAI 的镜像比较大，这次跳过了它的 53 道，剩下 10 个仓库的 240 道全用上了。每道题都带一份 issue 原文和一个 Docker 镜像，容器里的 `/testbed` 已经检出到出题时的代码版本。模型能读源码、改文件、跑测试，交卷时我们从工作目录里取出它留下的 patch。[数据集](https://huggingface.co/datasets/NovaSky-AI/SkyRL-v0-293-data) · [任务准备脚本](https://github.com/KMnO4-zx/Rondo-RL/blob/main/examples/swegym_grpo/prepare.py)

拿 `getmoto__moto-7023` 这道题来说。用户调用 `deregister_resource` 注销一个不存在的资源，预期收到 `EntityNotFoundException`，实际却收到了 Python 字典抛出的 `KeyError`。我翻了一条修这道题的 Codex 轨迹，前前后后一共调了 16 次模型。再打开最后的 `git diff`，只多了两行代码。[moto 的原始 issue](https://github.com/getmoto/moto/issues/7021)

![moto 的 issue #7021 报告注销未知 ARN 时会抛出 KeyError。Codex 的补丁新增两行、删除零行，在原来的 del 前检查资源是否存在。Rondo 在干净容器里验证，9 项测试全过，得 1 分。](./images/01b-task-flow.svg)

我们从数据包的 `validation` split 里挑题做测试集。里面原有 23 道题，来自训练题没出现过的仓库。我们先拿标准补丁走了一遍评分流程，筛掉 8 道镜像环境有问题、连标准补丁也拿不到 1 分的题。留下的 15 道来自 `astroid`、`marshmallow`、`pydicom` 和 `sqlfluff` 四个项目。

## 02 看看训练结果

这轮 GRPO 一共跑了 60 步。我拿第 30 步和第 60 步的 Qwen3.5-4B 跑了同一个测试集，15 道题，每题各试 16 次。Base 沿用之前在这组题上的成绩，也放一份通过 OpenRouter 跑的 hy4-flash 结果作参照。**avg@16** 看 240 次尝试里有多少次通过，**pass@16** 看 15 道题里有多少道至少通过了一次。

| 模型 | avg@16 · 通过的尝试 | pass@16 · 至少解出一次的题 |
| --- | ---: | ---: |
| Qwen3.5-4B · Base | 13.8%（33/240） | 40.0%（6/15） |
| Qwen3.5-4B · 30 step | 25.0%（60/240） | 60.0%（9/15） |
| Qwen3.5-4B · 60 step | **31.7%（76/240）** | **60.0%（9/15）** |
| hy4-flash（OpenRouter） | 89.2%（214/240） | 100%（15/15） |

![三组 Qwen 成绩与 hy4-flash 对比。中间的蓝柱从第 30 步的 25.0% 接到第 60 步的 31.7%，两个检查点的 pass@16 都是 60.0%](./images/08-eval-progress.png)

同样跑 240 次，Base 修对了 33 次，训完修对了 76 次，**多过了 43 次，avg@16 提高了 17.9 个百分点**。前 30 步，至少解出一次的题从 6 道涨到 9 道。后 30 步解出来的还是那 9 道，这 9 道题合起来又多过了 **16 次**。左图里，avg@16 的蓝柱因此长高了一截，pass@16 的蓝柱停在原处。

这 60 步在 PyTRIO 上一共花了 **1,822.69 元**。下图红框里是这次训练的账单。输入预填充（Prefill）用了 2,667.95M token，采样生成（Sample）用了 28.12M，训练（Train）用了 66.63M，三项合计 **2,762.70M token**（约 27.63 亿）。Prefill 里有 2,378.09M token 命中了缓存，按输入 token 算，**缓存命中率是 89.14%**。Codex 每一轮都会把前面的对话带回来，已经处理过的那段前缀经常可以复用。

![PyTRIO 用量账单，底部红框是这次 60 步训练对应的服务会话和费用](./images/pytrio-consum.png)

如果是跟着 Agentic RL Lab 学 GRPO，我建议先把 `examples/swegym_grpo/config.yaml` 里的 `steps` 从 60 改成 **10**。每步还是 4 道新题、每题试 16 次，跑完就有 40 道题、640 次修复尝试可以看。

![AutoDL 北京 A 区的 H20-NVLink 96 GB，单卡每小时 10.50 元](./images/autodl.png)

如果用 8 张 H20 跑 Polar RL，沿用这次的训练参数，估计跑完 60 步要 40 小时左右。按 AutoDL 报价，单卡每小时 10.50 元，8 张卡就是每小时 84 元，跑完这一轮的租卡费大约是 **3,360 元**。但最关键的问题是，这个价格也租不到 8 卡 H20 啊。

SwanLab 左图的 `rollout/failed` 数的是每步 64 个 session 里有多少个没正常收尾。这次绝大多数是碰到了 50 轮上限，留下的补丁照样会跑测试。平滑后大多在三四十个上下，前 30 步平均每步 **37.3 个**，后 30 步是 **32.4 个**。右图的 `rollout/reward_mean` 看补丁得分，这里只有 0 分和 1 分，所以它也是这一步的修复通过率。每步都换题，单步有起伏，平滑线整体比较稳，前后半程的平均 reward 从 **0.573 升到了 0.644**。

![SwanLab 的 60 步训练记录，左图是每步未正常结束的 session 数，右图是每步的平均 reward](./images/swanlab.png)

[Swanlab 完整训练记录](https://swanlab.cn/@kmno4/rondo-rl/v1/uwplw4/runs/799fqudc/chart)

统计了一下训练 session 的 trace 记录，有 **157 道**在 16 次尝试里既有修对的，也有没修对的。GRPO 会把每次尝试的 reward 减去同题的平均分，修对的得到正的 advantage，没修对的得到负的。要是 16 次全对或全错，减完就全是 0，这道题也就给不出更新信号。回头看测试集里的 `pydicom-1256`，第 30 步修对了 4/16 次，到第 60 步修对了 10/16 次，和后半程训练 reward 略有上升的方向一致。

在 PyTRIO Playground 测试 Base 和第 60 步的最终权重（`rondo-step-000059-sampler`）同一道小题，`strawberry` 里有几个 `r`？两边都答了 **3 个**，还都把单词逐个字母拆开，标出了那三个 `r`，都回答对了。并且训练后的模型思维链似乎更简洁了🤔

![PyTRIO Playground 同题对照。左边是 Base，右边是第 60 步的最终权重。两边都数出了 strawberry 里的 3 个 r，页面分别显示 860 和 688 个 token。](./images/playground.png)

训完我就把这个 4B 接到了自己的 Codex 里。权重已经在 PyTRIO 上了，点开第 60 步的 `sampler`，把 OpenAI 那栏的 Base URL 和 Model ID 复制过去，再填上自己的 PyTRIO API Key 就行。

![PyTRIO 权重页上第 60 步 sampler 的 OpenAI 接口配置](./images/pytrio-weights.png)

我发了句「你好哦～」，它 3 秒就回我了，速度还挺快的。

![Codex 里的对话，底部状态栏显示 rondo-step-000059-sampler](./images/codex-pytrio.png)

## 03 · 快速启动

我把这次用的配置放在了 `examples/swegym_grpo/`，默认就跑 240 道题、60 步。找一台 x86_64 Linux（glibc）机器，装好 uv、Docker、Node.js 22 和 npm，确认当前用户能跑 `docker ps`。Codex 和补丁测试在这台机器上跑，模型采样和权重更新交给 PyTRIO。第一次用 PyTRIO 可以跟着 Lab 的环境配置注册账号。[SWE-Gym 训练示例](https://github.com/KMnO4-zx/Rondo-RL/tree/main/examples/swegym_grpo) · [Agentic RL Lab 环境配置](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/getting-started/readme.md)

```bash
git clone https://github.com/KMnO4-zx/Rondo-RL.git
cd Rondo-RL
uv sync --frozen
uv run trio login
uv run swanlab login  # 用默认的在线模式记录训练曲线
PYTHONPATH=src uv run python -m rondo.harness  # 下载各个 harness 以供训练使用
```

接着准备训练题。直接运行 `prepare.py`，它会跳过 MONAI 的 53 道，把其余 240 道写进 `examples/swegym_grpo/tasks.jsonl`，只拉本机缺少的镜像。

```bash
docker login  # 可选，使用自己的 Docker Hub 账号拉镜像
uv run --with "swegym @ git+https://github.com/SWE-Gym/SWE-Bench-Package.git@16dd480cce9b27bf111a362d280881c6def5d2a7" \
  python examples/swegym_grpo/prepare.py
```

**想先看一眼 Base 怎么修 bug，可以试跑一轮。** 配置里的 `tasks_per_step: 4` 让 Rondo 随机抽 4 道训练题，命令里的 `--sessions 4` 让 Codex 对每道题独立试 4 次，合计 16 次尝试。这一轮只做修复和评分。第 10 节讲怎么跑测试集里的 15 道题。

```bash
PYTHONPATH=src uv run python -m rondo.rollout examples/swegym_grpo/config.yaml --sessions 4
```

**正式训练**在仓库根目录运行下面这条命令。Rondo 会自己启动网关，每步取 4 道新题，每题跑 16 个 session，最多 32 个同时运行。我这次跑完 60 步用了 20 小时 16 分钟。

```bash
PYTHONPATH=src uv run python -m rondo.train examples/swegym_grpo/config.yaml
```

每 6 步存一次检查点，权重地址记在 `runs/<运行时间>/checkpoints.jsonl`。想看某次尝试改了什么，打开同一目录下的 `step-*/`，里面有补丁、测试输出和逐轮日志。采样温度（`1.0`）、单次回复上限（8,192 个 token）和学习率（`4e-5`）都在 YAML 里。只想在本地记曲线，把 `swanlab.mode` 改成 `offline` 就可以跳过 SwanLab 登录。[示例配置](https://github.com/KMnO4-zx/Rondo-RL/blob/main/examples/swegym_grpo/config.yaml)

接下来，我会用一次修 bug 的过程，带你看看训练是怎么发生的。

## 04 · 4 道题怎么变成 64 次 rollout

![4 道题各跑 16 个独立 session，各个 Codex 容器通过同一个 Rondo 网关请求模型](./images/02-rollout.svg)

Rondo 把 240 道题打乱一次，每个训练 step 按顺序取接下来的 4 道，刚好 60 步走完。每道题开 16 个独立的 Codex session，所以一步有 **4 × 16 = 64 次 rollout**，服务器上最多 32 个同时运行。同一道题的 16 次尝试各有自己的容器和工作目录。即使第一个 Codex 已经修好了 bug，第二个打开文件时看到的还是原来的代码。

这么多个 Codex 同时请求模型，后台怎么知道哪几轮属于同一次尝试？Rondo 启动一个共享网关 `pytrio_shim`，把每个容器里的 Codex 都指向它。宿主机用 `trio login` 的凭据访问 PyTRIO，容器里给 Codex 配的 `RONDO_API_KEY` 则是它自己的 session ID。从读第一个文件到交卷，每轮模型请求都带同一个 ID。网关通过 PyTRIO 采样，把这一轮的输入 token、回复 token 和回复的 logprobs 记到对应 session 名下。工具仍在各自的容器里执行，下一轮请求再把工具结果带回来。[Codex 的启动配置](https://github.com/KMnO4-zx/Rondo-RL/blob/main/src/rondo/harness.py) · [网关实现](https://github.com/KMnO4-zx/Rondo-RL/blob/main/src/pytrio_shim/shim.py)

## 05 · 第一次读文件，网关记下了什么

![moto 实例的第一轮模型请求，内存保存训练所需的 token ID 和 logprobs，trace 日志保存计数与工具调用](./images/03-request-capture.svg)

回到刚才那个 `KeyError`。第一轮，模型看到 issue、工具定义和 Codex 带来的上下文，输入一共有 **8,185 个 token**。它生成了 **102 个回复 token**，其中的工具调用要求 Codex 执行 `cat moto/lakeformation/models.py`。命令输出回到对话之后，模型第二轮又请求读 `moto/lakeformation/exceptions.py`，正好去找仓库已经定义好的异常。

这儿有个读日志时容易看岔的地方。同一个字段 `response_tokens`，在网关的 `Session.requests` 里是一串长度为 102 的 **token ID**。旁边的 `logprobs` 也有 102 项，每项记录当时生成对应回复 token 的对数概率。到了磁盘上的 `*.trace.jsonl`，`response_tokens` 只写一个数字 `102`，同一行还会写回复原文、工具名、参数和采样耗时。我想回看模型做了什么，就打开这个文件。训练要用的那串 ID，则在 session 结束后和另外 15 轮的记录一起交给 `trajectory.build`。[逐轮日志是怎么写的](https://github.com/KMnO4-zx/Rondo-RL/blob/main/src/rondo/rollout.py)

## 06 · 文件内容读进来了，哪些 token 参与训练？

![将两次读文件请求按共同前缀拼成一条序列，再按下一个目标 token 对齐 logprob 和 advantage](./images/04-token-alignment.svg)

第二次请求里已经有了第一轮的题目、模型要求读文件的工具调用，以及刚读到的文件内容。如果第二轮 prompt 的开头和「第一轮 prompt + 第一轮回复」的 **token ID 逐个相同**，这一段历史只保留一份，再追加工具返回的内容和第二轮新生成的回复。这样，第一次请求读 `models.py` 的动作就只会算一次。这里要对到 token ID，因为同一段文字重新分词，有可能切成另一组 token。

每条可训练的链会整理成一个 `Datum`，也就是交给 PyTRIO 的一个训练样本。代码里用 `tokens[:-1]` 做输入、`tokens[1:]` 做目标，两边错开一位。每一列的 logprob 和 advantage 都跟这一列要预测的**目标 token** 对齐。

- `A₁ → O₀` 这一列，目标 `O₀` 是工具返回的文件内容。它留在序列里供后面阅读，这一列的 logprob 和 advantage 都填 0。
- `O₁ → A₂` 这一列，目标 `A₂` 是模型读完文件后自己生成的回复 token。这里保留 `A₂` 的采样 logprob，并给它这次尝试的 advantage。图里的 `−0.5`、`+0.75` 都是演示值。[训练样本的构造](https://github.com/KMnO4-zx/Rondo-RL/blob/main/src/rondo/trajectory.py)

## 07 · 对话压缩以后，还能接着拼吗？

![上下文压缩和子 agent 都可能改变相邻请求的前缀，同一 session 可以拆成多条训练序列](./images/05-compaction-and-subagents.svg)

如果 Codex 把前面十几轮对话压成一段摘要，下一轮开头就变了。Rondo 比较相邻两轮的 token，前缀对不上，就让压缩后的完整 prompt 开一条新链。前面已经采样的回复留在旧链里。摘要成为新链的输入，模型读完摘要后新生成的回复才有训练权重。

右边画的是另一种情况。假设父 agent 请求了一次，子 agent 借同一个 session ID 去查文件，随后父 agent 又继续请求。如果这两个交界处的前缀都对不上，就会得到三条链。**session ID 告诉 Rondo 哪些请求属于同一次修复，token 前缀决定相邻两轮能不能拼在一起。** 三条链共享这次修复最后拿到的分数。这次 Codex 配置里 `multi_agent = false`，右半张图演示的是框架如何处理子 agent 的请求。

## 08 · 补丁拿了 1 分，怎么分给前面 16 轮？

![在干净容器中测试补丁，再用同题各次尝试的分数算组内 advantage](./images/06-reward-and-advantage.svg)

那条 moto 轨迹最后留下的两行就在 `deregister_resource()` 里。删资源之前，先看看这个 ARN 存不存在。

```diff
+        if resource_arn not in self.resources:
+            raise EntityNotFound()
         del self.resources[resource_arn]
```

Codex 在自己的容器里跑过测试。Rondo 评分时还会另外开一个同镜像的干净容器，把补丁打进去，执行任务自带的测试脚本。评分容器只接收仓库的 diff，得分以它自己跑出来的结果为准。这道题指定了 1 项原先失败、修完要通过的测试（`FAIL_TO_PASS`），以及 8 项原先就通过、这次还得通过的测试（`PASS_TO_PASS`）。每项都得出现在输出里，状态为 `PASSED` 或 `XFAIL` 才得 1 分。有一项缺失或失败就得 0 分。这份两行的补丁最后拿到了 **1 分**。[补丁评分实现](https://github.com/KMnO4-zx/Rondo-RL/blob/main/src/rondo/eval.py)

GRPO 用同一道题的其他尝试作参照。为了好算，图里把一组缩成 4 次，得分是 `1、0、0、0`，均值就是 `0.25`。Rondo 算的是 `advantage = 本次 reward − 同题平均 reward`，于是成功的那次拿 `+0.75`，另外三次各拿 `−0.25`。一次 session 里，模型生成的回复 token 共享这个值，哪怕中间断成两条链也是如此。它提供的是整份补丁的反馈，没法据此判断第 5 次读文件单独值几分。

真实配置里每题有 16 次尝试。如果 16 次全过，或者全都没过，减完均值，每个 advantage 都是 0，这一组会跳过更新。还有个实际会碰到的区别，session 撞到 50 次模型调用上限时，工作目录里已有的补丁照常评分。整个 harness 跑满 40 分钟超时，则直接记 0 分。

## 09 · 拿到了采样 logprob，训练时还要算什么？

![对同一个回复 token 比较直接复用采样 logprob 与重算近端 logprob，两条路径都需要当前策略的训练前向](./images/07-policy-update.svg)

沿用第 06 节图里的 `A₂`。假设生成它时的 logprob 是 `−0.5`。PyTRIO 的 `sample_async` 已经把回复 token 和各自的 logprob 一起返回了，Rondo 直接把 `−0.5` 写入 `Datum`。为了取这个旧值，额外的无梯度前向是 **0 次**。

图右边画的是某些解耦训练配置会多做的事。训练端固定住更新前的策略，再看一遍相同的前缀，算它给同一个 `A₂` 的 logprob，图里举的是 `−0.4`。这样既保留了采样值，也拿到了一个近端策略的值，代价是 **1 次额外的无梯度前向**。verl 的 Bypass 模式和 AReaL 的同步 PPO 也可以复用采样值，verl Decoupled 和开启近端重算的 AReaL 解耦 PPO 用到后一种做法。[verl 的模式说明](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html#operating-mode-details) · [AReaL 的 PPO 实现](https://github.com/areal-project/AReaL/blob/f2cdd71b1f6ad7c37f453f3970622b4e368b0b60/areal/trainer/ppo/actor.py#L189-L212)

两条路都还要做真正的训练前向。Rondo 调用 `forward_backward_async`，让当前策略重新给这些目标 token 打分，用新旧 logprob 的差算概率比，结合 advantage 计算 `importance_sampling` loss 并反向传播。接着 `optim_step_async` 用 Adam 更新 LoRA。下一步开始时，Rondo 把更新后的权重交给采样器，Codex 又可以领下一批 issue 了。[训练主循环](https://github.com/KMnO4-zx/Rondo-RL/blob/main/src/rondo/train.py)

## 10 · 再看测试集里的 15 道题

评测用的是只做 rollout 的入口 `rondo.rollout`。准备数据时用 `prepare.py --split validation` 得到 `tasks.validation.jsonl`。单独复制一份 `tasks.py` 读这个文件，让评测 YAML 的 `tasks` 指向这份 Python 脚本，再设 `tasks_per_step=15`、`sessions_per_task=16`。评基座时可以直接跑，训练后的模型则用 `--checkpoint` 指定 `checkpoints.jsonl` 里对应的 `weights`。训练日志从 0 开始编号，`step-29` 和 `step-59` 就是图里的第 30 步和第 60 步。三组 Qwen 结果都用 Codex 和同一套补丁评分规则。

![测试集里每道题的通过次数。右侧依次列出 Qwen 的 Base、第 30 步和第 60 步，橙色菱形是 hy4-flash](./images/08-eval-progress.png)

右图每一行是一道题。顺着灰色空心圆、浅蓝方块、深蓝圆点看，就是 Qwen 从 Base 到第 30 步、再到第 60 步的通过次数。拿 Base 和第 60 步比，**9 道往右走，6 道留在原地，一道都没往左，哈哈。** `marshmallow-1343` 涨得最多，从 **3/16 到 13/16，再到 15/16**。

单看后 30 步，涨得最多的是 `pydicom-1256`，从 **4/16 到 10/16**。也有一道往回走的，`astroid-1333` 从 3/16 掉到了 1/16。它在两次评测里都至少修对过一次，只看 pass@16 就看不出这点差别。

我又看了看图底下那 6 道题。现在 60 步跑完，Qwen 的三个点还都叠在 0 上。比如 `pydicom-901`，Qwen 三轮评测加起来 48 次都没修对，hy4-flash 却过了 16/16。换到 `sqlfluff-2419`，Qwen 最后过了 16/16，hy4-flash 是 5/16。

## 11 · 展望

做完这次训练，终于是完成了我要做 Harness RL 训练的愿望了！接下来我会给 Rondo-RL 更多的 Examples，尝试更多的训练任务。也想做更多低成本的训练实验，想让更多没什么预算的学生群体也能参与到 Harness RL 训练中来。

希望有一天，Rondo-RL 能够像 Verl 和 AReaL 一样，成为一个通用的 Agentic RL 训练框架。
