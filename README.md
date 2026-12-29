<div align="center">

<a href="https://github.com/datawhalechina/agentic-rl-lab">
  <img src="images/agentic-rl-lab.png" alt="Agentic-RL Lab" width=100% />
</a>

<br>

<p>
  <strong>中文</strong> | <a href="./README_EN.md">English</a>
</p>

<p>
  复现和拆解前沿 LLM 强化学习算法，用更简单的代码和更低的算力门槛，把 GRPO、OPD、OPSD、GSPO、DAPO、Search-R1、ReTool、ToolRL、ALFWorld、Vision GRPO、TEMPO、AgentOPSD、Spec-o3、PyTrio-Jev、Harness RL 等方法跑起来，方便复现。
</p>

<p>
  <a href="https://pytrio.cn/"><img alt="PyTRIO" src="https://img.shields.io/badge/PyTRIO-Remote%20Training-d94a45?style=flat" /></a>
  <a href="https://swanlab.cn/"><img alt="SwanLab" src="https://img.shields.io/badge/SwanLab-Experiment%20Tracking-258f4b?style=flat" /></a>
  <a href="https://www.zhihu.com/people/feng-qi-xia-pian"><img alt="Zhihu" src="https://img.shields.io/badge/Zhihu-知乎-4362f6?style=flat" /></a>
  <a href="https://www.xiaohongshu.com/user/profile/63c2055e000000002502c58c"><img alt="Rednote" src="https://img.shields.io/badge/Rednote-小红书-e93c49?style=flat" /></a>
  <a href="https://github.com/datawhalechina/agentic-rl-lab"><img alt="visitors" src="https://komarev.com/ghpvc/?username=KMnO4-zx-agentic-rl-lab&amp;label=visitors&amp;color=1283c3&amp;style=flat" /></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.13%2B-306998?style=flat" />
</p>

</div>

<p align="center">
  💬 <strong>微信交流群：</strong>
  <a href="https://github.com/datawhalechina/agentic-rl-lab/issues/13">点击查看群二维码</a>
</p>

<p align="center">
  📖 <strong>在线阅读：</strong>
  <a href="https://datawhalechina.github.io/agentic-rl-lab/">中文实验手册</a> ·
  <a href="https://datawhalechina.github.io/agentic-rl-lab/en/">English</a>
</p>

<p align="center">
  🧭 <strong>专题研究：</strong>
  <a href="https://junxin-w.github.io/GRPO-Roadmap/">GRPO 研究路线图</a> ·
  <a href="https://junxin-w.github.io/GRPO-Roadmap/#problems">交互式研究树</a>
</p>

## 项目介绍

&emsp;&emsp;这是一个偏实验记录和教程的仓库。我会用 [PyTRIO](https://pytrio.com) 复现一组和 LLM / Agent RL 相关的强化学习算法，主要做三件事：

1. 先把算法讲明白：它从哪篇论文来，解决什么问题，核心变量是什么。
2. 再用可运行代码复现：数据、reward、loss、训练循环、SwanLab 记录都放在仓库里。
3. 我用 PyTRIO 写了一个轻量的 Harness RL 训练框架 [Rondo-RL](https://github.com/KMnO4-zx/Rondo-RL)。这次我把 Qwen3.5-4B 接进 Codex，让它学着修 GitHub issue。

> *&emsp;&emsp;我曾经很想深入研究 Agentic RL，但我当时看到的训练方案，动不动就要 4 卡、8 卡，训推一体的复杂度、现有框架（verl、Slime、Areal）高耦合的工程代码，让我迟迟没有动手。后来接触到 Tinker 和 PyTrio 之后才愈发觉得 Train API 是一个面向未来的大模型基础设施，才有机会以极低的门槛把这些 Agentic RL 算法复现学会并跑起来。我复现这 14 篇 Agentic RL 论文中的算法只用了不到两个月时间。现在的论文对我而言，最核心的内容只有几行公式而已，这就是 Train API 的真正魅力，可以剥离所有噪声和干扰项，为研究员和学习者留下最为核心的算法内容。*

> *&emsp;&emsp;所以我想，能不能让更多和我一样的人，也能早点开始？把算法讲明白，把代码写简单，把实验的入门成本降下来，让每一个有学习想法的人，可以动手试一试。我觉得研究和学习前沿技术的机会，不该取决于你在哪所学校、哪家公司，或者手里有多少张卡。我们能做的事情可能很小，但目前确实没有成体系的 Agentic RL 学习内容，Only datawhale can do！*

> *&emsp;&emsp;我要这天，不再高高在上。Agentic RL 属于每一个想要研究和学习它的人！*

## 文章目录

| 主题 | 内容 | 在线版 |
| --- | --- | --- |
| [环境配置与基础概念](./experiments/getting-started/readme.md) | 从零开始：装依赖、注册 PyTRIO 与 SwanLab、跑通第一次训练 | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/getting-started/) |
| [Loss Function](./experiments/loss-functions/readme.md) | 用直觉解释 `importance_sampling`、`ppo`、`cispo` 分别在优化什么 | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/loss-functions/) |
| [GRPO](./experiments/grpo/readme.md) | 复现 GSM8K 上的 GRPO，并比较 `importance_sampling` / `ppo` / `cispo` 三个 loss | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/grpo/) |
| [Vision GRPO](./experiments/vision-grpo/readme.md) | 在 GeoQA 上接入图片输入，解决几何数学题 | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/vision-grpo/) |
| [PyTrio-Jev](./experiments/pytrio-jev/readme.md) | 一顿麦当劳早餐，人人皆可训练自己的 Jev 决策模型 | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/pytrio-jev/) |
| [General OPD](./experiments/general-opd/readme.md) | 用 DeepMath-103K 跑通 Student 采样、Teacher 打分与 reverse KL 的最小闭环 | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/) |
| [Medical OPD](./experiments/medical-opd/readme.md) | 从 Medical SFT 出发，用 SAR-OPD 和 IDT-OPD 增强医疗能力，同时保持通用能力 | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/medical-opd/) |
| [DAPO](./experiments/dapo/readme.md) | 拆解四项核心改进，并记录 Dynamic Sampling 在真实训练中的时间成本 | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/dapo/) |
| [GSPO](./experiments/gspo/readme.md) | 将重要性比率与裁剪从 token 级提升到 sequence 级 | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/gspo/) |
| [OPSD](./experiments/opsd/readme.md) | 用固定的 step-0 Teacher 蒸馏 Student 自采样轨迹 | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/opsd/) |
| [AgentOPSD](./experiments/agentopsd/readme.md) | 用带 Skill 的 Self-Teacher 分配 turn-level credit | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/agentopsd/) |
| [Search-R1](./experiments/search-r1/readme.md) | 用 Qwen3.5-4B、PyTRIO 和可切换的在线搜索后端复现多轮搜索 RL | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/search-r1/) |
| [ReTool](./experiments/retool/readme.md) | 用 Qwen3.5-4B、PyTRIO 和本地代码沙箱复现代码交织的 Agentic RL | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/retool/) |
| [ToolRL](./experiments/toolrl/readme.md) | 用 Qwen3.5-4B 和 PyTRIO 复现 ToolRL，靠格式奖励与细粒度正确性奖励训练单步工具调用 | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/toolrl/) |
| [ALFWorld](./experiments/alfworld/readme.md) | 用 12K 长轨迹、真实 TextWorld 环境和 group-relative advantage 训练家务 Agent | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/alfworld/) |
| [TEMPO](./experiments/tempo/readme.md) | 算法级复现 macro-step 优化与生成式 critic | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/tempo/) |
| [Spec-o3](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/spec-o3/readme.md) | 用强化学习找星星：通过 SFT + GRPO，让模型边看光谱、边思考、边调用工具 | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/spec-o3/) |
| [Tournament-GRPO](./experiments/tournament-grpo/readme.md) | 让同题研究报告两两比赛，用淘汰赛胜场构造 GRPO 奖励 | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/tournament-grpo/) |
| [SWE-Gym](./experiments/swegym/readme.md) | 用 Rondo-RL 跑 60 步 GRPO，让 Codex 里的 Qwen3.5-4B 根据补丁的测试结果学习修 bug | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/swegym/) |
| [Score Centering](./experiments/score-centering/readme.md) | 用延迟同步制造采样器与训练器失配，复现 Score Centering 并与 CISPO 比较 | [阅读](https://datawhalechina.github.io/agentic-rl-lab/experiments/score-centering/) |

## 学习建议

&emsp;&emsp;第一次接触 LLM 强化学习，建议按 [环境配置与基础概念](./experiments/getting-started/readme.md) → [Loss Function](./experiments/loss-functions/readme.md) → [GRPO](./experiments/grpo/readme.md) 的顺序走：先把环境装好、看懂 loss，再在 GSM8K 上跑通第一次训练。GRPO 跑通之后按兴趣挑一条线：想接着研究策略更新，看 [DAPO](./experiments/dapo/readme.md) 和 [GSPO](./experiments/gspo/readme.md)；想学蒸馏，按 [General OPD](./experiments/general-opd/readme.md) → [Medical OPD](./experiments/medical-opd/readme.md) → [OPSD](./experiments/opsd/readme.md) 的顺序读；想做多轮工具调用的 Agentic RL，走 [Search-R1](./experiments/search-r1/readme.md) → [ReTool](./experiments/retool/readme.md) → [ALFWorld](./experiments/alfworld/readme.md)。[Vision GRPO](./experiments/vision-grpo/readme.md)、[Spec-o3](./experiments/spec-o3/readme.md)、[TEMPO](./experiments/tempo/readme.md)、[AgentOPSD](./experiments/agentopsd/readme.md)、[Tournament-GRPO](./experiments/tournament-grpo/readme.md) 这几章都建立在前面章节的基础上，放最后看；[PyTrio-Jev](./experiments/pytrio-jev/readme.md) 是独立的一篇，不依赖其他章节。

&emsp;&emsp;已经熟悉 PPO / GRPO 的同学，Loss Function 和 GRPO 两章的正文可以跳过，照着环境配置那章把 PyTRIO 和 SwanLab 配好、跑通第一次训练（跑的就是 GRPO 的 demo），然后直接从 DAPO、General OPD 或 Search-R1 读起，想做 Agentic RL 就选 Search-R1。

&emsp;&emsp;不同的强化学习算法各有适用场景，优化的侧重点也不尽相同。GRPO 是大模型强化学习中常用的算法之一，许多后续工作都在它的基础上做了改进，DAPO 和 GSPO 就是其中的代表。为了更深入地理解 GRPO 的原理和局限，我们在 [GRPO 研究路线图](https://junxin-w.github.io/GRPO-Roadmap/#problems) 中梳理了实际训练中常见的问题及其成因，并对比了不同方法解决同一问题的思路。

## 快速启动

&emsp;&emsp;第一次接触本项目，建议先读 [环境配置与基础概念](./experiments/getting-started/readme.md)：注册账号、登录、跑通第一次训练按顺序走一遍，全程不需要 GPU。

&emsp;&emsp;如果是直接 clone 这个仓库：

```bash
git clone https://github.com/datawhalechina/agentic-rl-lab.git
cd agentic-rl-lab
uv sync
```

&emsp;&emsp;运行 Spec-o3 的数据下载、SFT、GRPO、评测和绘图命令，见 [Spec-o3 快速开始](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/spec-o3/start.md)。

&emsp;&emsp;Spec-o3 新增 RL epoch 3 开发集结果：同一批 256 题，Qwen3.5-4B 答对 **175 题（68.36%）**，Qwen3.5-9B 答对 **191 题（74.61%）**，Macro F1 分别为 **70.93% / 75.94%**。完整对照与评测设置见 [Spec-o3 Blog](./experiments/spec-o3/readme.md)。

&emsp;&emsp;运行 ALFWorld、TEMPO 或 AgentOPSD 章节时，需要额外安装 TextWorld 环境依赖：

```bash
uv sync --extra alfworld
```

&emsp;&emsp;如果只想把某个 demo 脚本拎到自己的项目里跑，当前基础依赖为：

```bash
uv add \
  "datasets>=5.0.0" \
  "httpx>=0.28.1" \
  "math-verify>=0.9.0" \
  "matplotlib>=3.11.0" \
  "modelscope>=1.38.1" \
  "numpy>=2.5.1" \
  "openai>=2.44.0" \
  "python-dotenv>=1.2.2" \
  "pytrio==0.2.11" \
  "swanlab==0.10.4" \
  "torch>=2.9.1" \
  "torchvision>=0.27.1" \
  "tqdm>=4.68.3"
```

&emsp;&emsp;Search-R1 直接调用 DeepSeek 官方 Search API，使用 `httpx`，无需额外安装搜索封装。详见[快速启动指南](./experiments/search-r1/start.md)。

&emsp;&emsp;ALFWorld 的 optional extra 对应：

```bash
uv add --optional alfworld "alfworld==0.4.2" "spacy==3.8.13"
```

## 用户故事

&emsp;&emsp;前几天在小红书分享记忆张量（MemTensor）的论文，评论区有位朋友说，他已经入职这家公司，面试时简历里写的就是本仓库的 [AgentOPSD](./experiments/agentopsd/readme.md)！加上好友才发现，刚入门时耐心帮他答疑的 Datawhale 思语，也是我的好朋友。哈哈，世界真小。看来学会 Agentic RL 是真能找到工作啊🤔。目前确实没有其他更好 Agentic RL 教程，Only datawhale can do！

&emsp;&emsp;顺便安利一下他们开源的原生记忆模型 [MemT-1.0](https://github.com/MemTensor/MemT-1.0)，欢迎[下载体验](https://huggingface.co/collections/MemTensor/memt-1)～

## 🙏 致谢

### 核心贡献者

- [宋志学-项目负责人](https://github.com/KMnO4-zx)（Datawhale 成员）

### 内容贡献者

- [MRLE](https://github.com/mrle0429)（北京交通大学）：[Tournament-GRPO](./experiments/tournament-grpo/readme.md)
- [陈展博](https://github.com/2Anblo)（UIUC）：[ToolRL](./experiments/toolrl/readme.md)
- [陆俊林](https://github.com/lujunlin-cn)（云南大学）：[Score Centering](./experiments/score-centering/readme.md)
- [王骏鑫](https://github.com/junxin-w)（东北大学）：[GRPO-Roadmap](https://junxin-w.github.io/GRPO-Roadmap/)

&emsp;&emsp;想为这个仓库贡献内容？欢迎！请先阅读 [贡献指南](./CONTRIBUTING.md)：新增算法章节请先开 Issue 提案，修复和文档改进可以直接提 PR。

### 特别感谢

- 感谢 [@Sm1les](https://github.com/Sm1les) 对本项目的帮助与支持
- 感谢 [PyTRIO 官方团队](https://pytrio.com) 对本项目的支持
- 感谢 [Kimi 全球大使计划](https://www.kimi.com/zh-cn/lp/kimi-ambassador) 对项目作者的支持
- 感谢 [OpenAI Codex for Open Source 计划](https://developers.openai.com/community/codex-for-oss) 为项目作者提供的 ChatGPT Pro 订阅支持
- 感谢 [火山 Hero 计划](https://www.volcengine.com/) 对项目作者的支持
- 感谢所有为本项目做出贡献的开发者们 ❤️

<div align=center style="margin-top: 30px;">
  <a href="https://github.com/datawhalechina/agentic-rl-lab/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=datawhalechina/agentic-rl-lab" />
  </a>
</div>

## Star History

<div align="center">
  <img src="./images/star-history-20261229.png" alt="GitHub Star History" width="700" />
</div>

## License

See [LICENSE](./LICENSE).
