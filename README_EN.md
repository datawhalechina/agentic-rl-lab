<div align="center">

<a href="https://github.com/datawhalechina/agentic-rl-lab">
  <img src="images/agentic-rl-lab.png" alt="Agentic-RL Lab" width=100% />
</a>

<br>

<p>
  <a href="./README.md">中文</a> | <strong>English</strong>
</p>

<p>
  Reproduce and dissect frontier LLM reinforcement learning algorithms — GRPO, OPD, OPSD, GSPO, DAPO, Search-R1, ReTool, ToolRL, ALFWorld, Vision GRPO, TEMPO, AgentOPSD, Spec-o3, PyTrio-Jev, Harness RL and more — with simpler code and lower barriers to accessing compute.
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
  💬 <strong>WeChat Group:</strong>
  <a href="https://github.com/datawhalechina/agentic-rl-lab/issues/13">Click to view the group QR code</a>
</p>

<p align="center">
  📖 <strong>Read online:</strong>
  <a href="https://datawhalechina.github.io/agentic-rl-lab/en/">English handbook</a> ·
  <a href="https://datawhalechina.github.io/agentic-rl-lab/">简体中文</a>
</p>

<p align="center">
  🧭 <strong>Research topics:</strong>
  <a href="https://junxin-w.github.io/GRPO-Roadmap/">GRPO Roadmap</a> ·
  <a href="https://junxin-w.github.io/GRPO-Roadmap/#problems">Interactive research tree</a> (in Chinese)
</p>

## Introduction

This is a lab notebook and tutorial-style repository. I use [PyTRIO](https://pytrio.com) to reproduce a set of reinforcement learning algorithms related to LLM / Agent RL, with three goals in mind:

1. Explain each algorithm clearly first: which paper it comes from, what problem it solves, and what its core variables are.
2. Then reproduce it with runnable code: data, reward, loss, training loop, and SwanLab tracking are all in this repo.
3. I built [Rondo-RL](https://github.com/KMnO4-zx/Rondo-RL), a lightweight harness RL framework that uses PyTRIO. For the SWE-Gym experiment, I plugged Qwen3.5-4B into Codex and trained it to fix bugs reported in GitHub issues.

> *I had long wanted to dig deep into Agentic RL, but the training setups I saw at the time routinely called for four or eight GPUs. The complexity of combining training and inference, along with the tightly coupled code in existing frameworks such as verl, Slime, and Areal, kept me from getting started. After discovering Tinker and PyTRIO, I became increasingly convinced that Train APIs are infrastructure for the future of large language models. They gave me a way to reproduce, understand, and run these Agentic RL algorithms with an exceptionally low barrier to entry. I reproduced the algorithms from these 14 Agentic RL papers in less than two months. Now, when I read a paper, its essence comes down to just a few lines of equations. That is the real appeal of Train APIs: stripping away all the noise and distractions so researchers and learners can focus on the core algorithms.*

> *So I wondered: could more people like me get started sooner? Explain the algorithms clearly, simplify the code, and lower the cost of getting started with experiments, so anyone who wants to learn can try them hands-on. I believe the opportunity to study and research frontier technology should not depend on which school you attend, which company you work for, or how many GPUs you have. What we can do may be small, but there is still no systematic collection of Agentic RL learning materials. Only Datawhale can do it!*

> *I want the sky to be within everyone's reach. Agentic RL belongs to everyone who wants to learn about it and research it!*

## Table of Contents

| Topic | Content | Read online |
| --- | --- | --- |
| [Environment Setup and Core Concepts](./experiments/getting-started/readme.md) | From scratch: install dependencies, register PyTRIO and SwanLab, and run your first training | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/getting-started/) |
| [Loss Function](./experiments/loss-functions/readme.md) | An intuitive explanation of what `importance_sampling`, `ppo`, and `cispo` are each optimizing | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/loss-functions/) |
| [GRPO](./experiments/grpo/readme.md) | Reproduce GRPO on GSM8K and compare the `importance_sampling` / `ppo` / `cispo` losses | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/grpo/) |
| [Vision GRPO](./experiments/vision-grpo/readme.md) | Add image inputs on GeoQA and train Qwen3.5-4B to solve geometry multiple-choice questions with rule-based rewards | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/vision-grpo/) |
| [PyTrio-Jev](./experiments/pytrio-jev/readme.md) | For the price of a McDonald's breakfast, anyone can train their own Jev decision model | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/pytrio-jev/) |
| [General OPD](./experiments/general-opd/readme.md) | A minimal closed loop on DeepMath-103K: Student sampling, Teacher scoring, and reverse KL | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/general-opd/) |
| [Medical OPD](./experiments/medical-opd/readme.md) | Starting from Medical SFT, boost medical capability with SAR-OPD and IDT-OPD while preserving general ability | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/medical-opd/) |
| [DAPO](./experiments/dapo/readme.md) | Dissect the four core improvements and measure the real time cost of Dynamic Sampling in training | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/dapo/) |
| [GSPO](./experiments/gspo/readme.md) | Lift the importance ratio and clipping from the token level to the sequence level | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/gspo/) |
| [OPSD](./experiments/opsd/readme.md) | Distill the Student's self-sampled trajectories with a fixed step-0 Teacher | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/opsd/) |
| [AgentOPSD](./experiments/agentopsd/readme.md) | Use a skill-guided Self-Teacher for turn-level credit assignment | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/agentopsd/) |
| [Search-R1](./experiments/search-r1/readme.md) | Reproduce multi-turn search RL with Qwen3.5-4B, PyTRIO, and switchable online search backends | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/search-r1/) |
| [ReTool](./experiments/retool/readme.md) | Reproduce code-interleaved Agentic RL with Qwen3.5-4B, PyTRIO, and a local code sandbox | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/retool/) |
| [ToolRL](./experiments/toolrl/readme.md) | Reproduce ToolRL with Qwen3.5-4B and PyTRIO, training single-step tool calls with a format reward and fine-grained correctness rewards | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/toolrl/) |
| [ALFWorld](./experiments/alfworld/readme.md) | Train a household agent with 12K-token long trajectories, a real TextWorld environment, and group-relative advantage | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/alfworld/) |
| [TEMPO](./experiments/tempo/readme.md) | Algorithm-level reproduction of macro-step optimization with a generative critic | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/tempo/) |
| [Spec-o3](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/spec-o3/readme.md) | Find stars with reinforcement learning: use SFT + GRPO to interleave spectral inspection, reasoning, and tool use | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/spec-o3/) |
| [Tournament-GRPO](./experiments/tournament-grpo/readme.md) | Compare research reports for the same query in knockout tournaments and use wins as GRPO rewards | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/tournament-grpo/) |
| [SWE-Gym](./experiments/swegym/readme.md) | Train Qwen3.5-4B in Codex with Rondo-RL for 60 GRPO steps, using patch test results as the reward for fixing bugs | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/swegym/) |
| [Score Centering](./experiments/score-centering/readme.md) | Reproduce Score Centering under delayed sampler sync on GSM8K and compare SC, CISPO, and CISPO + SC | [Read](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/score-centering/) |

## Suggested Learning Path

If you are new to LLM reinforcement learning, follow [Environment Setup and Core Concepts](./experiments/getting-started/readme.md) → [Loss Function](./experiments/loss-functions/readme.md) → [GRPO](./experiments/grpo/readme.md): set up the environment, understand the losses, then run your first training on GSM8K. Once GRPO is running, pick a track by interest: to keep digging into policy updates, read [DAPO](./experiments/dapo/readme.md) and [GSPO](./experiments/gspo/readme.md); to learn distillation, read [General OPD](./experiments/general-opd/readme.md) → [Medical OPD](./experiments/medical-opd/readme.md) → [OPSD](./experiments/opsd/readme.md) in order; for multi-turn tool-use Agentic RL, go [Search-R1](./experiments/search-r1/readme.md) → [ReTool](./experiments/retool/readme.md) → [ALFWorld](./experiments/alfworld/readme.md). [Vision GRPO](./experiments/vision-grpo/readme.md), [Spec-o3](./experiments/spec-o3/readme.md), [TEMPO](./experiments/tempo/readme.md), [AgentOPSD](./experiments/agentopsd/readme.md), and [Tournament-GRPO](./experiments/tournament-grpo/readme.md) all build on the earlier chapters, so save them for last; [PyTrio-Jev](./experiments/pytrio-jev/readme.md) is a standalone chapter that does not depend on any other.

If you already know PPO / GRPO, you can skip the main text of the Loss Function and GRPO chapters: follow the environment setup chapter to configure PyTRIO and SwanLab and run your first training (it is the GRPO demo), then start directly from DAPO, General OPD, or Search-R1 — choose Search-R1 if you want to do Agentic RL.

Reinforcement learning algorithms suit different use cases and focus on different aspects of training. GRPO is widely used in reinforcement learning for large language models, and many later methods, including DAPO and GSPO, build on it. To explore how GRPO works and where it falls short, we put together the [GRPO Roadmap](https://junxin-w.github.io/GRPO-Roadmap/#problems) (in Chinese). It traces common training problems to their causes and compares what different methods change and why.

## Quick Start

If this is your first time with the project, start with [Environment Setup and Core Concepts](./experiments/getting-started/readme.md): register your accounts, log in, and run your first training step by step — no GPU is needed at any point.

If you want to clone this repository directly:

```bash
git clone https://github.com/datawhalechina/agentic-rl-lab.git
cd agentic-rl-lab
uv sync
```

For Spec-o3 data preparation, SFT, GRPO, evaluation, and plotting commands, see the [Spec-o3 Quick Start](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/spec-o3/run.html).

New Spec-o3 RL epoch 3 results on the same 256 development examples: Qwen3.5-4B answers **175 correctly (68.36%)**, and Qwen3.5-9B answers **191 correctly (74.61%)**, with Macro F1 scores of **70.93% / 75.94%**, respectively. See the [Spec-o3 article](./experiments/spec-o3/readme.md) for the full comparison and evaluation settings.

To run the ALFWorld, TEMPO, or AgentOPSD chapters, you also need the TextWorld environment dependencies:

```bash
uv sync --extra alfworld
```

If you only want to pull a single demo script into your own project, the current base dependencies are:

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

Search-R1 calls the official DeepSeek Search API through `httpx`. See the [quickstart](./experiments/search-r1/start.md) for API key setup.

The ALFWorld optional extra corresponds to:

```bash
uv add --optional alfworld "alfworld==0.4.2" "spacy==3.8.13"
```

## User Stories

A few days ago, I shared a MemTensor paper on Xiaohongshu. A reader commented that they'd joined the company, and [AgentOPSD](./experiments/agentopsd/readme.md) from this repo was the project on their interview résumé! After we connected, we discovered that Siyu from Datawhale, who had patiently helped them get started, is also a good friend of mine. Haha, small world! Looks like learning Agentic RL really can help you land a job 🤔. There really isn't a better Agentic RL tutorial out there right now. Only Datawhale can do it!

A quick shout-out to their open-source native-memory model, [MemT-1.0](https://github.com/MemTensor/MemT-1.0): [download it and give it a try](https://huggingface.co/collections/MemTensor/memt-1)!

## 🙏 Acknowledgments

### Core Contributors

- [Song Zhixue - Project Lead](https://github.com/KMnO4-zx) (Datawhale Member)

### Content Contributors

- [MRLE](https://github.com/mrle0429) (Beijing Jiaotong University): [Tournament-GRPO](./experiments/tournament-grpo/readme.md)
- [Chen Zhanbo](https://github.com/2Anblo) (UIUC): [ToolRL](./experiments/toolrl/readme.md)
- [Lu Junlin](https://github.com/lujunlin-cn) (Yunnan University): [Score Centering](./experiments/score-centering/readme.md)
- [Wang Junxin](https://github.com/junxin-w) (Northeastern University): [GRPO-Roadmap](https://junxin-w.github.io/GRPO-Roadmap/)

Want to contribute to this repo? Welcome! Please read the [Contributing Guide](./CONTRIBUTING_EN.md) first: open an Issue proposal before starting a new algorithm chapter; fixes and docs improvements can go straight to a PR.

### Special Thanks

- Thank you to [@Sm1les](https://github.com/Sm1les) for helping and supporting this project.
- Thank you to the [PyTRIO team](https://pytrio.com) for supporting this project.
- Thank you to the [Kimi Ambassador Program](https://www.kimi.com/zh-cn/lp/kimi-ambassador) for supporting the project author.
- Thank you to the [OpenAI Codex for Open Source program](https://developers.openai.com/community/codex-for-oss) for providing the project author with a ChatGPT Pro subscription.
- Thank you to the [Volcano Engine Hero Program](https://www.volcengine.com/) for supporting the project author.
- Thank you to all the developers who have contributed to this project ❤️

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
