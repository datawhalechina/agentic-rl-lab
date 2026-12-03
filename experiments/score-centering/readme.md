# 用 PyTRIO 复现 Score Centering：采样器和训练器没对齐，梯度会往哪儿跑？

> [快速启动指南](./start.md) · [训练入口](./train.py) · [SC 与重要性修正](./loss.py) · [SwanLab 公开实验](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/v1/zl9p4a/runs) · [论文](https://arxiv.org/abs/2609.20807) · [作者实现](https://github.com/martin-marek/score-centering)

推理引擎负责出答案，训练引擎拿着这些答案更新模型。论文作者做了一个实验：只给采样器的权重加一份固定噪声。噪声较小时，表现最好的几条训练曲线几乎重合；噪声加大后，有些方法一开始还能学，训练到后面奖励才掉下去。在论文图 3 最强的噪声档，能持续稳定训练的几种方法都用到了 Score Centering（SC）。同一个奖励函数，换了出答案的模型，为什么连更新方向都会变？

本章和 GRPO 章节都按 GSM8K 最终答案是否正确给分，换一种读者容易复现的办法制造失配：训练器继续更新，让采样器多用几轮旧权重。先说我们实际看到的结果。短训后，CISPO 在 64 题里答对 60 题，加 SC 后答对 56 题。把同步间隔拉长后，加 SC 的验证曲线从高点最多掉 1 题，CISPO 最多掉 4 题；但在新留的 128 道题上，仍是 CISPO 多答对 2 题。要读懂这两组数字，得先看 SC 从梯度里减掉了什么。

## 一条回答怎样改变下次出词的概率？

同一道题让模型答 8 次。如果只有 2 次答对，平均奖励就是 $2/8=0.25$。用每条回答的奖励减去这个平均数，就得到它的**优势** $A$（advantage）。答对的回答拿到 $+0.75$，答错的拿到 $-0.25$。本章把这个数分给该回答里每个生成的 token。至于怎样改模型才能更容易生成其中某个 token，就要看 **score**。

把已经写出的文字记作前缀 $h$，下一步可能写出的任意 token 记作 $v$，实际抽中的那个记作 $y$。两个概率要分清：$q_v=q(v\mid h)$ 是**出答案时的采样器**在这个位置抽中 $v$ 的概率，$p_v=p_\theta(v\mid h)$ 是**此时的训练器**给同一候选的概率。$\theta$ 是训练器当前可调整的参数。以下各式都固定同一个前缀。

$$
s_y=\nabla_\theta\log p_\theta(y\mid h),\qquad
\text{这个位置对未加权策略梯度的贡献}=A\,s_y .
$$

可以把 $\log p_y$ 想成地图上的海拔，把当前参数想成你站的位置。$s_y$ 就是脚下的上坡箭头：沿它迈一小步，模型下次在这里写出 $y$ 的概率就会升高。$A$ 决定顺着箭头走还是反着走，也给这一步乘上一个倍数。答对时顺着走，答错时反着走；如果两条回答在某处的 score 恰好相同，前面那条答对回答在这里推的力度就是答错回答的三倍。实际更新会把不同位置的贡献加起来。

![同一坡面和起点。左图人物向右上坡，右图人物向左下坡。蓝色 score 箭头都向右，橙色梯度贡献分别为正 0.75 倍和负 0.25 倍的 score。](./images/advantage-and-score.png)

图中只画一个参数方向。两幅图固定同一个前缀和同一个词，蓝色 $s_y$ 完全相同。橙色 $A\,s_y$ 画在参数轴上：左边向右，长度是蓝箭头的 $3/4$；右边向左，长度是蓝箭头的 $1/4$。它们表示一个 token 对梯度的贡献，实际的参数步长还取决于优化器和学习率。

## 为什么每次都给 +1，模型也可能越走越偏？

暂时去掉组内减均值，直接拿奖励 $+1$ 乘 score，单独看这一项会怎么走。如果只剩甲、乙两个 token（图里的 token A 和 B，字母在这张图里只是词名），训练器认为甲出现的概率是 0.6，采样器却以 0.8 的概率抽到甲。先只调甲的 logit，也就是 softmax 之前甲的那个分数。在这个方向上，抽到甲时 score 为 $1-0.6=+0.4$，抽到乙时为 $0-0.6=-0.6$。

![同一前缀的两个候选。训练器确定原始 score，按采样器的概率平均得到 +0.2。分别减去 +0.2 后，加权均值回到零。](./images/score-centering-intuition.png)

按训练器自己的概率抽样，平均是 $0.6\times0.4+0.4\times(-0.6)=0$。按采样器的概率抽，平均却是 $0.8\times0.4+0.2\times(-0.6)=+0.2$。甲和乙拿到的奖励一样，仅仅因为甲更常被抽到，训练器平均就会继续提高甲的概率。论文把这种与任务好坏无关的更新分量叫作漂移（drift）。

**Score Centering 怎么改？** 先算采样器在这个位置平均会给出怎样的 score，再从实际抽中 token 的 score 里减去它。$\bar s=\sum_v q_v s_v$ 表示把所有候选的 score 按采样概率加权求和，$\mathbb E_q$ 表示按这个采样分布取平均：

$$
g_{\mathrm{SC}}=A(s_y-\bar s),\qquad
\mathbb E_q[A(s_y-\bar s)]=\operatorname{Cov}_q(A,s_y).
$$

图里只需从甲、乙各减 0.2，便得到 $+0.2$ 和 $-0.8$。常数信号乘上去，平均更新恰好为零；当优势随回答变化时，右边的协方差保留了优势与出词方向一起变化的部分。这里算的是**同一前缀**上可能出哪些词。GRPO 减掉的是**同一道题**八条完整回答的平均奖励，两次减均值作用在不同的地方。实现里只拿到采样器的 Top-8，中心化也是近似的。

## 从 IS、PPO、CISPO 到 Score Centering

### IS 给旧数据重新加权

把概率比记为 $r_y=p_y/q_y$。假设某个词在旧采样器里只有 10% 的概率，在当前训练器里已有 30%，那么 $r_y=3$，这次抽到它就按三份计。IS 的单个 token 更新方向为 $A\,r_y s_y$。如果同一前缀上所有可能的词都被采样分布覆盖，而且概率比精确，常数信号下 $\mathbb E_q[r_y s_y]=\sum_v p_v s_v=0$。实际只抽有限条回答，少数大权重的词可能主导一次更新。

### PPO 给已达到目标的 token 限速

沿用 GRPO 示例里的 PPO 裁剪目标。设 $\epsilon$ 是允许概率比在 1 两侧变动的幅度，$\operatorname{clip}$ 把比值限制在给定区间内。PPO 对每个生成位置最大化

$$
\min\!\left(r_y A,\ \operatorname{clip}(r_y,1-\epsilon,1+\epsilon) A\right).
$$

还看 $A>0$ 的回答：如果 $r_y$ 已经超过上限，再提高这个词的概率也不会增加这一项目标。对 $A<0$ 的回答，当概率比已经低于下限，继续压低概率也不再给这一项带来收益。本章保留组内优势，直接调用仓库同款 `forward_backward(..., loss_fn="ppo")`；把传入的优势除以本批生成 token 总数，与本章自定义损失的归一化口径对齐。[GRPO 的 PPO 入口](../grpo/01-demo-sync.py) · [本章训练入口](./train.py)

### CISPO 把大权重封顶

沿用上面的例子，概率比为 3，而本章的上限为 2。CISPO 会用 2 乘这个词的 score，仍有更新。写成式子是 $A\,w_y s_y$，其中 $w_y=\min(r_y,2)$。实现时把 $w_y$ 当固定权重，只对训练器的 $\log p_y$ 回传。原论文把这个单侧截断规则叫 TIS，代码和 SwanLab 保留 `tis`；本章沿用 GRPO 的名称 CISPO。仓库示例默认上限为 4，这里取 2。[仓库 CISPO 实现](../grpo/01-demo-sync.py) · [本章损失函数](./loss.py)

### 加上 SC 要减去哪一个平均数？

单独用 SC，减去的是普通 score 的均值 $\sum_v q_v s_v$。给 CISPO 加 SC，抽到的词已经带权重，因此要把**每个候选自己的权重**放进求和：

$$
g_{\mathrm{CISPO+SC}}= A\left(w_y s_y-\sum_v q_v w_v s_v\right).
$$

这样即使多个候选都触发了截断，也能在完整分布上减掉截断后剩下的平均方向。这就是代码里 `sc` 和 `tis-sc` 两条分支的区别。

## 一批回答怎样变成一次 PyTRIO 更新？

![GSM8K 训练闭环，组内判分、采样器回读 Top-8、训练器计算自定义损失并按间隔刷新采样快照。](./images/score-centering-rollout.png)

1. **采样与判分。** 一批取 4 道 GSM8K 训练题，每题用同一个采样快照生成 8 条回答，保留真实 token 和当时的 logprob。本章按原实验记录还原 Qwen3.5-4B 实际收到的提示词，判分时取最后一个 `\boxed{…}`，归一化后与标准答案比较。答对给 1 分，其余给 0 分。比如八条回答中有两条答对，这两条的优势是 $1-2/8=0.75$，另外六条是 $-0.25$。全对或全错的组跳过，整批都没有信号时不会调用优化器。[采样代码](./rollout.py) · [提示词模板](./prompt-template.json) · [本章判分函数](./reward.py)
2. **找回同一前缀上的候选。** IS、PPO 和 CISPO 都只用实际采到的 token。SC 两组还需要知道同一位置原本可能生成哪些 token，所以让**当时生成回答的那个快照**回读“题目 + 原回答”，用 `topk_prompt_logprobs` 取生成位置的 8 个候选及各自的 $\log q_v$。计算采样 token 的概率比时仍用生成时保存的 $\log q_y$；采样温度为 1，top-p 为 1。[Top-K 回读](./rollout.py)
3. **让训练器给相同候选算出可回传的分数。** PyTRIO 自定义 loss 每个输入位置只返回一个指定目标的 logprob。代码把模型输入固定为“题目 + 去掉末 token 的回答”，把实际生成的 token 放在第一列目标，另八列依次放同位置的候选 ID。九列共享输入前缀，只有目标不同。SC 两组取生成区间的 $\log p$，调用 `forward_backward_custom` 得到梯度。PPO 只送一列目标，额外传入采样时的 logprob 和优势，prompt 部分的优势填零。五组都用 Adam 更新 LoRA，rank 为 32，学习率为 $4\times10^{-5}$。[Datum 与训练入口](./train.py)
4. **按实验设置刷新采样器。** 首轮每 4 个采样轮次刷新；压力实验每 16 次**实际参数更新**刷新。两个计数器在零优势批次上会分开。验证使用当前训练器导出的快照；用于下一批 rollout 的快照仍按原间隔刷新。[压力实验入口](./staleness_trial.py)

### Top-8 以外的概率去了哪里？

把八个候选记为 $H$。实现保留它们原本的概率，剩余质量用训练器的尾部分布近似。设 $\rho=(1-\sum_{v\in H}q_v)/(1-\sum_{v\in H}p_v)$，则尾部每个候选近似满足 $q_v\approx\rho p_v$。利用 $\sum_v p_v\nabla\log p_v=0$，SC 的期望 score 可写成头部求和，只需对八个候选的 logprob 回传。对应的单 token 损失为

$$
L_{\mathrm{SC}}=-A\left[\log p_y-
\sum_{v\in H}\operatorname{sg}(q_v-\rho p_v)\log p_v\right].
$$

这里 $\operatorname{sg}$ 表示停止梯度。CISPO + SC 则把头部系数改成 $\min(p_v,2q_v)-\min(1,2\rho)p_v$，采样项改成 $\operatorname{sg}(w_y)\log p_y$。这两条式子分别对应 `token_objective` 的 `sc` 和 `tis-sc` 分支。可以先在本地运行小词表测试，把自动微分的结果和逐个候选显式求和的梯度对上，再启动云端训练。[损失函数](./loss.py) · [梯度测试](./test_loss.py)

## 首轮实验：五种方法在同一批 64 题上答对几道？

想自己试一下，最小实验跑三组：单独 SC、CISPO + SC、CISPO。从仓库根目录执行下面的命令。第一次运行先同步环境并登录，脚本会自动下载 GSM8K。三组各采样 20 轮，各自训练结束后自动在同一批 64 题上评测。

```shell
uv sync --frozen
uv run --frozen trio login
uv run --frozen swanlab login
uv run --frozen python experiments/score-centering/train.py --method sc
uv run --frozen python experiments/score-centering/train.py --method tis-sc
uv run --frozen python experiments/score-centering/train.py --method tis
```

这三组本次实付 **¥10.20**。按 PyTRIO 服务会话拆开，单独 SC 的训练和终评各为 ¥5.07、¥0.07，CISPO + SC 各为 ¥3.98、¥0.06，CISPO 各为 ¥0.97、¥0.05。三组训练合计 **¥10.02**，终评合计 **¥0.18**。SwanLab 可以看训练曲线，逐题结果保存在本章 `outputs/`。三组跑完后可以直接以 CISPO 为参照，数一数加上 SC 后有几题由错转对、几题由对转错。[逐题对照命令](./start.md)

首轮从 Qwen3.5-4B 出发，训练种子为 42。五组按相同题目顺序各采样 20 轮，在同一批 64 道 GSM8K 测试题上贪心解码，最多生成 384 个 token。PPO 是按相同配置单独补跑的对照。各组轨迹由自己的采样器生成，因此有效更新数会有差异。

| 方法 | 答对 | 准确率 | 有效更新 | 训练循环耗时 |
|---|---:|---:|---:|---:|
| Base | 53/64 | 82.81% | 0 | — |
| IS | 57/64 | 89.06% | 12 | 554 s |
| PPO | 56/64 | 87.50% | 15 | 231 s |
| CISPO | 60/64 | 93.75% | 14 | 625 s |
| SC | 58/64 | 90.63% | 15 | 725 s |
| CISPO + SC | 56/64 | 87.50% | 16 | 712 s |

这一轮 CISPO 的终评结果最好，比 Base 多答对 7 题，也比 CISPO + SC 多答对 4 题。逐题配对后，CISPO 与 CISPO + SC 共同答对 55 题、共同答错 3 题；只有 CISPO 答对的有 5 题，只有 CISPO + SC 答对的有 1 题。PPO 与 CISPO + SC 都是 56/64。逐题对照 Base，PPO 多做对 3 题，原本答对的都保住了；CISPO + SC 多做对 5 题，同时丢了 2 题。PPO 的训练循环耗时 231 秒，实付 ¥1.17；终评另用 56 秒，实付 ¥0.08。[PPO 训练记录](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/runs/mksqcr2q) · [PyTRIO 单价](https://pytrio.cn/home/pricing)

![Base 和五组训练模型在相同 64 道题上的答对题数。柱高从零起，柱顶标注实际题数。](./images/round1-accuracy.png)

单独用 SC 也做了终评。它在相同的 64 题上答对 **58 题**，保住了 Base 原来答对的 53 题，又做对了 5 题。这里的 58/64 是单独 SC 的结果，56/64 才是把 SC 加到 CISPO 上的结果。[单独 SC 的首轮记录](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/runs/u3vrkqxf)

不过，首轮只跑了一个训练种子，测试集也只有 64 道题。4 题的差距值得记录，但不能直接外推成稳定的算法排名。

## 压力实验：把两次同步之间的距离拉长

首轮里，加 SC 少答对了 4 题。单看这 64 题，分不清是 SC 在这个任务里帮不上忙，还是短训中两边的策略本来就很接近。第二轮先测量失配，再选一个确实能拉开概率比的刷新间隔，比较 CISPO、单独 SC 和 CISPO + SC。CISPO 与 CISPO + SC 这一对回答“已有截断修正时，再做中心化有多少收益”；单独 SC 提供只用中心化时的表现。

### 先固定回答，量出采样器落后多少

从 GSM8K 训练划分中独立留出 24 道校准题，用初始采样器每题生成 8 条回答，共 192 条、45,470 个 token。把这批回答保留下来，分别交给经过 0、7、8、15、16 次更新的训练器重新打分。前缀和抽中的词都没换，此时概率比的变化才反映训练器走了多远。

![五个滞后档位的柱状对比。左图是题均对数概率差，中图是所有采样 token 的概率比 P99，右图是题均超过截断上限的比例。](./images/staleness-calibration.png)

看中图，滞后 0 次时 $p/q$ 的第 99 百分位数（P99）是 **1.090**，滞后 7 次为 **1.419**，15 次为 **1.670**。再看右图，这三个档位里 $p/q>2$ 的比例分别为 0、0.293%、0.607%。左、右两图先在每道题内求平均，再对 24 题等权平均；中图合并所有采样 token 求分位数。每 8 次更新刷新，下一次刷新前采样器最多落后 7 次；每 16 次刷新则最多落后 15 次。两档都能测出差异，我们选后者做压力实验。[校准脚本](./staleness_calibration.py)

## 训练时最应该看哪些指标？

压力档固定种子 31415，每 16 次有效更新刷新采样器。SwanLab 按采样批次记录，下面的图按有效更新数对齐。同样走到第 64 次更新，CISPO 用了 81 个采样批次，单独 SC 用了 88 个，CISPO + SC 用了 95 个。只有产生了非零优势，采样才会带来一次参数更新。[CISPO](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/runs/ap9fvh6i) · [CISPO + SC](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/runs/cm70fsry) · [SC](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/runs/cnnhujpy)

| 指标 | 它在回答什么问题？ |
| --- | --- |
| `train/reward` | 这一批采到的回答里，有多少答对了？ |
| `train/zero_group_fraction` | 有多少题的八条回答全对或全错，给不出组内优势？ |
| `train/effective_updates` | 到这里，优化器实际更新了几次？ |
| `train/sampler_lag` | 生成这一批回答时，采样器的权重落后训练器几次更新？ |
| `train/ratio_p99` | 在参与更新的回答里，99% 的生成 token 的概率比 $p/q$ 在什么值以下？ |
| `train/ratio_above_cap` | 这些 token 里，有多大比例真的超过了 CISPO 的权重上限 2？ |
| `validation/accuracy` | 用当前权重回答同一批 32 道验证题，能答对几道？每 4 次有效更新测一次，一题占 3.125 个百分点。 |

下图两栏放在一起读。三组的 P99 都低于 2，下栏却有非零值：仍有少数词越过阈值。CISPO 和 CISPO + SC 在这里截断权重；单独 SC 没有截断，这条曲线只用来观察概率比的尾部。

![压力训练每次有效更新的概率比 P99（上）与超过 CISPO 上限 2 的 token 比例（下）。](./images/round2-training-ratios.png)

## 验证曲线回落更少，新题多答对了吗？

![三组在同一批 32 道验证题上每四次有效更新评一次，每条线都包括更新前的基线和第 64 步，共 17 个点。](./images/round2-validation.png)

CISPO 在第 28 次更新时答对 30 题，到第 36 次降为 26 题，从此前高点最多掉了 **4 题**。CISPO + SC 在这 17 个点里最多掉 **1 题**。但把整段曲线按步数平均（梯形积分除以 64），CISPO 的准确率是 **90.23%**，CISPO + SC 是 **83.98%**。只看末点，顺序又反过来，两者分别是 28/32 和 30/32。单独 SC 的步数平均准确率是 **86.23%**，最高点 30 题，随后降到 27 题，最大回撤 **3 题**。这里测到的是验证准确率的回落幅度，梯度漂移本身没有被直接测量。

| 方法 | 原来用过的 64 道测试题 | 新留出的 128 道测试题 |
|---|---:|---:|
| CISPO | 60/64（93.75%） | 122/128（95.31%） |
| SC | 59/64（92.19%） | 120/128（93.75%） |
| CISPO + SC | 56/64（87.50%） | 120/128（93.75%） |

新测试集上，CISPO 与 CISPO + SC 共同答对了 117 题、共同答错了 3 题。剩下 8 题里，只有 CISPO 答对的有 5 题，只有 CISPO + SC 答对的有 3 题。加上 SC 后，确实有原本做错的题翻对了，但丢掉的题更多，净差是 2 题。单独 SC 与 CISPO + SC 虽然同为 120/128，却各有 4 道题只有自己答对。

### 为什么加上 SC 后，终评没有更高？

先看截断有多少机会起作用。对一个固定前缀，精确 IS 满足 $\sum_v q_v r_v s_v=0$。CISPO 把大于 2 的权重压到 2，才会留下一个需要中心化的平均方向。在两组压力训练中，$p/q>2$ 的 token 比例即使取**单批最高值**，也分别只有 **0.65% 和 0.40%**。延迟同步确实放大了失配，但触发截断的词仍少。日志还缺少这些词各自的梯度大小和方向，因此这个比例只能解释为什么额外收益可能有限，单凭它算不出 SC 修正了多少漂移。

再看训练长度和题目难度。首轮只采样 20 轮，压力档只做 64 次有效更新。原论文关心的是偏差经过多次更新后逐渐累积，我们观测到的只是其中一段。另一方面，Base 在原 64 题上已经答对 53 题；压力档的 CISPO 在新 128 题上也只错 6 题。组合方法要让终评分数更高，既得救回其中的错题，也得保住已经做对的题。这次它救回 3 题、丢掉 5 题。训练时间短、答题起点高都是解读这次结果时要考虑的条件，还没有对照能把这两题的差距归因给其中一项。

## 这次复现有哪些边界？

第一，我们在 GSM8K 上用 Qwen3.5-4B 做 LoRA 训练，只通过延迟刷新采样快照制造失配。压力档每 16 次有效更新刷新一次，刷新前最多落后 15 次。原论文还研究了固定权重噪声和量化；这里对采样分布也只回读 Top-8，没有单独测 Top-128 的影响。[原论文 §4.1、§5.2–5.3](https://arxiv.org/abs/2609.20807)

第二，单独 SC 在首轮完成了终评。压力档最初把预算集中在 CISPO 和 CISPO + SC 上；单独 SC 在第 16 次更新存下了训练权重、优化器和下一批训练题的位置，随后从这个断点续训到第 64 次有效更新，并在与另外两组相同的 64 道原题和 128 道新题上完成终评。前 16 步的训练与验证沿用原始记录。[单独 SC 的压力档记录](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/runs/cnnhujpy)

第三，每轮各用一个训练种子。压力档三组都更新了 64 次，但用到的采样批次数不同。在同一批 32 道验证题上，更新前单独 SC 就答对 24 题，另两组各答对 26 题。比较曲线的绝对高度时要把这个起点差异考虑进去。最大回撤取自 17 次固定验证，反映的是这些观测点之间的答题变化。单次训练和这 32 道验证题都不足以判断换个种子或拉长训练后，哪种方法更稳。

## 小结

GRPO 用同题多条回答算出优势 $A$，告诉模型该鼓励还是抑制这条回答。SC 再问一步：在这个前缀上，光是照采样器的习惯出词，平均就会把参数往哪里推？从实际 token 的 score 里减去这个平均方向，再乘优势，才得到 SC 的更新。叠加 CISPO 时，算平均前要先给每个候选词乘上它自己的截断权重。

这次 GSM8K 短训里，单独 SC 从 Base 的 53/64 提到 58/64。拉长同步间隔、训练到 64 次有效更新后，单独 SC 和 CISPO + SC 都在新题上答对 120/128，CISPO 答对 122/128。三者的验证曲线从此前高点最多分别回落 3 题、1 题和 4 题。读这次实验，回撤看整条验证曲线，答题效果看同一批题的逐题得失。[快速启动与离线复算](./start.md)

## 参考资料

### 论文与作者实现

1. Martin Marek、Max Ryabinin，2026。第 5 节比较不同失配条件下的训练表现，附录 A.2 给出 SC 与重要性采样组合时的修正项。[Score Centering Stabilizes Off-policy Reinforcement Learning](https://arxiv.org/abs/2609.20807) · [作者代码](https://github.com/martin-marek/score-centering)
2. John Schulman 等，2017。正文中 PPO 对照组使用的裁剪目标见论文第 3 节。[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
3. MiniMax，2025。CISPO 对重要性权重做截断，再把它作为固定权重乘在 logprob 上。[MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585)

### 数据与模型

- 数据集使用 GSM8K 的 `main` 配置，训练与终评分别从官方训练和测试划分取题。[GSM8K 数据卡](https://huggingface.co/datasets/openai/gsm8k)
- 所有训练组共用 Qwen3.5-4B 基座。[Qwen3.5-4B 模型卡](https://huggingface.co/Qwen/Qwen3.5-4B)

### 本章实现与实验记录

- 同题多次采样与组内优势的背景见 GRPO 章节；本章在自己的目录中实现判分；SC 的可微 logprob 通过 PyTRIO 自定义损失接口取得。[GRPO 章节](https://datawhalechina.github.io/agentic-rl-lab/experiments/grpo/) · [PyTRIO 自定义损失](https://docs.pytrio.com/guide/custom_loss)
- 四种修正规则、复现实验命令和逐步训练指标分别见[本章损失函数](./loss.py)、[快速启动](./start.md)和 [SwanLab 公开记录](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/v1/zl9p4a/runs)。
