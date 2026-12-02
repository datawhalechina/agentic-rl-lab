# Score Centering with PyTRIO: What happens to the gradient when the sampler falls behind?

> [Quick start](./start.md) · [Training script](./train.py) · [Score centering and importance weighting](./loss.py) · [Public SwanLab runs](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/v1/zl9p4a/runs) · [Paper](https://arxiv.org/abs/2609.20807) · [Authors’ implementation](https://github.com/martin-marek/score-centering)

The inference engine generates answers. The training engine uses them to update the model. In the paper, the authors add fixed noise to the sampler’s weights. With little noise the best reward curves almost overlap. With more noise, some methods learn initially and lose reward later. At the highest noise level in Figure 3, the methods that sustain training all use Score Centering (SC). Why does changing which model generates the answers change the direction of an update when the reward stays the same?

We keep the GSM8K grader from the GRPO chapter and create mismatch by letting the sampler use old weights while the trainer continues to update. After short training, CISPO answers 60 of 64 questions correctly and CISPO + SC answers 56. With longer intervals between refreshes, adding SC reduces the largest observed validation drawdown from four questions to one. On 128 fresh questions, CISPO still answers two more correctly. To interpret those results, consider what SC subtracts from the gradient.

## How does one answer change the probability of the next token?

Ask the model the same question eight times. If two answers are correct, the mean reward is $2/8=0.25$. Subtract it from each answer’s reward to obtain its **advantage** $A$. A correct answer gets $+0.75$ and an incorrect answer gets $-0.25$. Every generated token in an answer receives that advantage. The **score** tells us how changing the model parameters affects the probability of a particular token.

Let $h$ be the prefix, $v$ any possible next token, and $y$ the token actually drawn. The **sampler** drew from $q_v=q(v\mid h)$. The **current trainer** assigns that same candidate probability $p_v=p_\theta(v\mid h)$, where $\theta$ denotes the trainable parameters. All the following expressions hold the prefix fixed.

$$
s_y=\nabla_\theta\log p_\theta(y\mid h),\qquad
\text{contribution to the unweighted policy gradient}=A\,s_y .
$$

Think of $\log p_y$ as the elevation on a map and the current parameters as your position. The arrow $s_y$ points uphill. A small step along it increases the probability of generating $y$ here next time. The sign of $A$ tells you which way to walk, and its magnitude scales the contribution. If two tokens in different answers have the same score, the correct answer in our example pushes three times as hard as the incorrect one, in the opposite direction. An update sums contributions over positions.

![Same slope and starting point. The blue score points right in both panels. The orange contributions are +0.75 and −0.25 times the score.](./images/advantage-and-score.png)

Only one parameter direction is shown. The two panels fix the prefix and token, so their blue $s_y$ arrows are identical. On the parameter axis the orange $A\,s_y$ points right with three quarters of the blue arrow’s length on the left, and left with one quarter of its length on the right. Each is a token’s contribution. The optimizer and learning rate also affect the parameter step.

## Why can the model drift when every reward is +1?

Set group centering aside for a moment and multiply the score by a constant reward of +1. Suppose there are two tokens, A and B. Here the letters are token names. The trainer gives A probability 0.6, while the sampler draws it with probability 0.8. Consider the derivative with respect to A’s logit, its value before the softmax. The score is $1-0.6=+0.4$ when we draw A and $0-0.6=-0.6$ when we draw B.

![Two candidates at one prefix. Their raw scores have a sampler-weighted mean of +0.2. Subtracting +0.2 from both restores a zero mean.](./images/score-centering-intuition.png)

Drawing from the trainer gives a mean of $0.6\times0.4+0.4\times(-0.6)=0$. Drawing from the sampler gives $0.8\times0.4+0.2\times(-0.6)=+0.2$. Although both tokens receive the same reward, the trainer tends to increase A’s probability simply because the sampler selects it more often. The paper calls this task-independent component *drift*.

**What does SC change?** Compute the score the sampler would produce on average at this position and subtract it from the observed score. Here $\bar s=\sum_v q_v s_v$ weights each candidate by its sampling probability, and $\mathbb E_q$ denotes expectation over that distribution.

$$
g_{\mathrm{SC}}=A(s_y-\bar s),\qquad
\mathbb E_q[A(s_y-\bar s)]=\operatorname{Cov}_q(A,s_y).
$$

In the figure, subtracting 0.2 from both scores gives $+0.2$ and $-0.8$. A constant signal now produces a zero mean update. With varying advantages the covariance retains the part of the score that varies with advantage. SC averages across possible tokens at **one prefix**. GRPO subtracts the mean reward across eight complete answers to **one question**. Our sampler returns only the top eight candidates, so our centering is approximate.

## From IS, PPO and CISPO to Score Centering

### IS reweights old data

Write the probability ratio as $r_y=p_y/q_y$. A token that had a 10% sampling probability and now has a 30% trainer probability receives weight three. Its IS contribution is $A\,r_y s_y$. With full sampling support and exact ratios, $\mathbb E_q[r_y s_y]=\sum_v p_v s_v=0$ for a constant signal. In a finite batch a few highly weighted tokens can dominate an update.

### PPO limits the incentive to keep pushing a token

We use the clipped PPO objective from the GRPO example. The parameter $\epsilon$ specifies the interval around one, and $\operatorname{clip}$ restricts the ratio to that interval. At each generated position, PPO maximizes

$$
\min\!\left(r_y A,\ \operatorname{clip}(r_y,1-\epsilon,1+\epsilon) A\right).
$$

For a positive advantage, increasing the probability once the ratio passes the upper bound no longer improves this term. For a negative advantage, decreasing the probability below the lower bound has the analogous effect. We retain group-relative advantages, call `forward_backward(..., loss_fn="ppo")` and divide advantages by the batch’s total generated-token count to match the normalization of our custom losses. [PPO in the GRPO example](../grpo/01-demo-sync.py) · [Training script](./train.py)

### CISPO caps large weights

With a ratio of 3 and a cap of 2, CISPO still updates the token, multiplying its score by 2. The contribution is $A\,w_y s_y$ with $w_y=\min(r_y,2)$. Treat the weight as fixed and backpropagate through $\log p_y$. The paper calls this one-sided rule TIS. Our scripts and SwanLab use `tis`, while this chapter follows the repository’s name CISPO. The repository example defaults to a cap of 4. We use 2. [Repository CISPO example](../grpo/01-demo-sync.py) · [Loss implementation](./loss.py)

### Which mean does SC subtract?

Standalone SC subtracts the mean raw score $\sum_v q_v s_v$. CISPO weights the observed token. When centering CISPO, each candidate therefore needs its own weight inside the sum.

$$
g_{\mathrm{CISPO+SC}}= A\left(w_y s_y-\sum_v q_v w_v s_v\right).
$$

Over the full distribution this subtracts the mean remaining after truncation, even if multiple candidates reach the cap. That distinction corresponds to the `sc` and `tis-sc` branches in the loss.

## How does PyTRIO turn a batch of answers into an update?

![GSM8K training loop with group grading, sampler top-eight scoring, custom trainer loss and periodic sampler refreshes.](./images/score-centering-rollout.png)

1. **Generate and grade.** For each of four GSM8K questions, one snapshot generates eight answers. Save the sampled tokens and their original log probabilities. The GRPO prompt and grader extract the final `\boxed{…}` and compare its normalized value with the reference. An exact match earns 1, everything else 0. If two of eight are correct, their advantages are 0.75 and the other six have advantage −0.25. Skip uniform-reward groups. A batch with no signal skips the optimizer. [Rollout](./rollout.py) · [Grader](../grpo/gsm8k.py)
2. **Recover the candidates at each prefix.** IS, PPO and CISPO need only the sampled token. For the two centered methods, the same snapshot that generated an answer scores the original prompt and answer with `topk_prompt_logprobs`. This yields eight candidate IDs and their $\log q_v$ at each generated position. The sampled ratio still uses the $\log q_y$ saved during generation. Sampling temperature and top-p are both 1. [Sampler scoring](./rollout.py)
3. **Obtain differentiable trainer scores.** PyTRIO returns one target log probability per position and input. Feed it the prompt and all but the final generated token. The first target column holds the actual answer tokens. The next eight columns hold candidate IDs at the same positions. With shared input prefixes, `forward_backward_custom` can backpropagate through the generated positions’ log probabilities. PPO uses one target column and passes the sampled log probabilities and advantages, with zero advantage on the prompt. All five methods use Adam, LoRA rank 32 and a learning rate of $4\times10^{-5}$. [Training inputs and update](./train.py)
4. **Refresh the sampler.** The short runs refresh every four rollout rounds. The stress runs refresh every 16 effective optimizer updates. Zero-advantage batches separate these counters. Validation uses a snapshot of the current trainer. Rollouts keep their scheduled snapshot. [Stress-run script](./staleness_trial.py)

### What happens to probability mass outside the top eight?

Let $H$ contain the eight candidates. We preserve their original probabilities and approximate the remaining sampling mass by the shape of the trainer’s tail. With $\rho=(1-\sum_{v\in H}q_v)/(1-\sum_{v\in H}p_v)$, the approximation gives $q_v\approx\rho p_v$ in the tail. Since $\sum_v p_v\nabla\log p_v=0$, we can compute the approximate mean score using just the head terms. This gives the per-token loss

$$
L_{\mathrm{SC}}=-A\left[\log p_y-
\sum_{v\in H}\operatorname{sg}(q_v-\rho p_v)\log p_v\right].
$$

Here $\operatorname{sg}$ stops the gradient. For CISPO + SC, the head coefficient becomes $\min(p_v,2q_v)-\min(1,2\rho)p_v$, and the sampled term becomes $\operatorname{sg}(w_y)\log p_y$. These are the `sc` and `tis-sc` branches in `token_objective`. The small-vocabulary test compares autodiff with the gradient obtained by summing explicitly over candidates. [Loss](./loss.py) · [Gradient test](./test_loss.py)

## Short runs: how many of the same 64 questions did each method solve?

The smallest hands-on comparison runs standalone SC, CISPO + SC and CISPO. Run the commands below from the repository root. On first use, sync the environment and log in. The scripts download GSM8K automatically. Each method runs 20 rollout rounds and then evaluates its final checkpoint on the same 64 questions.

```shell
uv sync --frozen
uv run --frozen trio login
uv run --frozen swanlab login
uv run --frozen python experiments/score-centering/train.py --method sc
uv run --frozen python experiments/score-centering/train.py --method tis-sc
uv run --frozen python experiments/score-centering/train.py --method tis
```

These three runs cost **¥10.20** on our PyTRIO bill. The training and final-evaluation sessions cost ¥5.07 and ¥0.07 for SC, ¥3.98 and ¥0.06 for CISPO + SC, and ¥0.97 and ¥0.05 for CISPO. That totals **¥10.02 for training** and **¥0.18 for evaluation**. View the curves in SwanLab and find per-question results in `outputs/`. Once the three runs finish, use CISPO as the reference to count which answers changed in each direction. [Paired comparison command](./start.md)

All five training runs started from Qwen3.5-4B, used seed 42, and sampled the same questions in the same order for 20 rounds. Each checkpoint used greedy decoding with a limit of 384 generated tokens on the same 64 GSM8K test questions. The PPO run was added later with the same configuration. Each policy sampled its own answers, so the number of effective updates varied.

| Method | Correct | Accuracy | Effective updates | Training loop time |
|---|---:|---:|---:|---:|
| Base | 53/64 | 82.81% | 0 | — |
| IS | 57/64 | 89.06% | 12 | 554 s |
| PPO | 56/64 | 87.50% | 15 | 231 s |
| CISPO | 60/64 | 93.75% | 14 | 625 s |
| SC | 58/64 | 90.63% | 15 | 725 s |
| CISPO + SC | 56/64 | 87.50% | 16 | 712 s |

CISPO solved seven more questions than Base and four more than CISPO + SC. Comparing the latter pair question by question, both answered 55 correctly and missed three. Only CISPO solved five, and only CISPO + SC solved one. PPO and CISPO + SC both reached 56/64. Relative to Base, PPO gained three and lost none, while CISPO + SC gained five and lost two. PPO’s training loop took 231 seconds and cost ¥1.17. Its final evaluation took 56 seconds and cost ¥0.08. [PPO run](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/runs/mksqcr2q) · [PyTRIO pricing](https://pytrio.cn/home/pricing)

![Questions solved by Base and five checkpoints on the same 64 questions. Bars start at zero and are labeled with counts.](./images/round1-accuracy.png)

Standalone SC solved **58 of 64**, retaining all 53 correct Base answers and gaining five. The combined CISPO + SC method solved 56. [Standalone SC short run](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/runs/u3vrkqxf)

There was one training seed and a 64-question test set. The four-question difference describes this run and set. A general ranking would require further evidence.

## Stress test: increase the interval between sampler refreshes

The short comparison alone cannot distinguish a small effect of SC on this task from a small mismatch between the two policies. In the second round we measured the mismatch, chose a refresh interval that widened the probability ratios, and compared three methods. The CISPO pair tests what centering adds to truncated weighting, while standalone SC shows what centering alone achieves.

### Keep the answers fixed and measure sampler lag

We held out 24 calibration questions from the GSM8K training split. The initial sampler generated eight answers each, giving 192 answers and 45,470 tokens. Trainers at updates 0, 7, 8, 15 and 16 rescored those same answers. Keeping the prefixes and sampled tokens fixed isolates the change in assigned probabilities.

![Five lag levels. The panels show mean log-probability gap by question, pooled token-ratio P99, and mean fraction above the cap by question.](./images/staleness-calibration.png)

At lags of 0, 7 and 15 updates, the 99th percentile (P99) of $p/q$ was **1.090**, **1.419** and **1.670**. The fractions above 2 were 0, 0.293% and 0.607%. The left and right panels average within each question and weight the 24 questions equally. The middle panel pools tokens before computing the quantile. Refreshing every eight updates allows a maximum lag of seven. Every 16 allows a maximum lag of 15. Both produced a measurable difference. We selected the latter for the stress run. [Calibration script](./staleness_calibration.py)

## Which training metrics should I watch?

The stress runs use seed 31415 and refresh the sampler every 16 effective updates. SwanLab logs rollout batches. The figures align methods by effective update count. Reaching 64 updates took 81 batches for CISPO, 88 for SC and 95 for CISPO + SC. A batch must produce a nonzero advantage for an optimizer update to occur. [CISPO](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/runs/ap9fvh6i) · [CISPO + SC](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/runs/cm70fsry) · [SC](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/runs/cnnhujpy)

| Metric | What does it measure? |
| --- | --- |
| `train/reward` | Fraction of sampled answers in this batch that were correct |
| `train/zero_group_fraction` | Fraction of questions whose eight answers were all right or all wrong, yielding zero group advantages |
| `train/effective_updates` | Number of optimizer updates so far |
| `train/sampler_lag` | How many updates the sampler was behind when generating the batch |
| `train/ratio_p99` | The 99th percentile of $p/q$ over generated tokens in answers used for this update |
| `train/ratio_above_cap` | Fraction of those tokens whose ratio exceeded the CISPO cap of 2 |
| `validation/accuracy` | Performance of current weights on the same 32 validation questions, measured every four updates. Each question is worth 3.125 percentage points. |

Read the panels together. P99 stayed below 2 in all three runs, yet a small fraction of tokens did cross the threshold. CISPO and CISPO + SC truncate those weights. For standalone SC the fraction is a diagnostic of the ratio tail.

![Ratio P99 and fraction of tokens above 2 at each effective update in the stress runs.](./images/round2-training-ratios.png)

## Did a smaller validation drawdown translate into more correct answers on new questions?

![Correct answers on 32 fixed validation questions for each method, measured every four updates from update 0 to 64 for 17 observations.](./images/round2-validation.png)

CISPO solved 30 validation questions at update 28 and 26 at update 36, its largest peak-to-later-point drop of **four questions**. CISPO + SC dropped at most **one** across the 17 observations. Averaging accuracy over updates by trapezoidal integration divided by 64 gives **90.23%** for CISPO and **83.98%** for CISPO + SC. The final point reverses their order at 28/32 and 30/32. Standalone SC averaged **86.23%** and fell from a high of 30 to 27, a drawdown of **three**. These curves measure validation performance. We did not measure gradient drift directly.

| Method | Original 64 test questions | Fresh 128 test questions |
|---|---:|---:|
| CISPO | 60/64 (93.75%) | 122/128 (95.31%) |
| SC | 59/64 (92.19%) | 120/128 (93.75%) |
| CISPO + SC | 56/64 (87.50%) | 120/128 (93.75%) |

On the fresh set, CISPO and CISPO + SC both solved 117 and missed three. Five were correct only for CISPO and three only for CISPO + SC. Adding SC gained three answers and lost five, a net loss of two. Standalone SC and CISPO + SC each solved 120/128, but each solved four questions that the other missed.

### Why might adding SC have yielded no gain at final evaluation?

For a fixed prefix, exact IS gives $\sum_v q_v r_v s_v=0$. Capping weights above 2 is what leaves a mean direction for centering to remove. Even the largest single-batch fractions with $p/q>2$ were just **0.65% for CISPO and 0.40% for CISPO + SC**. Delayed refreshes widened the mismatch, yet relatively few tokens triggered clipping. We did not log those tokens’ individual gradient magnitudes or directions, so their frequency suggests limited opportunity for a gain but cannot quantify the correction.

The short experiment lasted only 20 rollout rounds and the stress experiment only 64 effective updates. The paper considers bias accumulating over longer training. Base already solved 53 of the original 64 questions, and CISPO missed only six of the 128 fresh ones. Improving that result requires recovering mistakes while retaining correct answers. CISPO + SC recovered three and lost five. Short training and limited headroom matter when interpreting the result. We have no control that attributes the two-question gap to either factor.

## What are the limits of this reproduction?

We trained Qwen3.5-4B with LoRA on GSM8K, creating mismatch by delaying sampler refreshes. A refresh interval of 16 effective updates permits a maximum lag of 15. The paper also studied fixed weight noise and quantization. We retrieved the top eight candidates without a separate top-128 comparison. [Paper, Sections 4.1 and 5.2–5.3](https://arxiv.org/abs/2609.20807)

Standalone SC completed the short evaluation. For the stress comparison the initial budget prioritized the two CISPO runs. At update 16 we saved standalone SC’s weights, optimizer state and position in the training-question sequence. We resumed to update 64 and evaluated the same 64 original and 128 fresh questions. The first 16 updates and their validations are taken from the original history. [Standalone SC stress run](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/runs/cnnhujpy)

Each round used one training seed. The three stress runs made 64 effective updates but consumed different numbers of batches. On the same 32 validation questions, standalone SC already scored 24/32 at update zero while the other two scored 26/32. Consider those starting points when comparing curve heights. Maximum drawdown captures changes observed at the 17 validation points. The data do not resolve stability across seeds or longer runs.

## Summary

GRPO uses multiple answers to a question to compute the advantage $A$, which sets the sign and strength of the learning signal. SC asks which direction the sampler’s choice of tokens would push the parameters on average at this prefix. Subtract that direction from the sampled score, then multiply by the advantage. With CISPO, weight each candidate by its own truncated ratio before taking the mean.

In the short GSM8K run standalone SC improved from Base’s 53/64 to 58/64. With a longer refresh interval and 64 effective updates, SC and CISPO + SC each scored 120/128 on fresh questions and CISPO scored 122/128. Their maximum observed validation drops were three, one and four questions, respectively. The validation histories describe drawdown, while the paired final answers show what each method gained and lost. [Quick start and offline analysis](./start.md)

## References

### Papers and authors’ implementation

1. Martin Marek and Max Ryabinin (2026). Section 5 compares mismatch settings. Appendix A.2 gives the correction for combining score centering with importance weighting. [Score Centering Stabilizes Off-policy Reinforcement Learning](https://arxiv.org/abs/2609.20807) · [Authors’ code](https://github.com/martin-marek/score-centering)
2. John Schulman et al. (2017). Section 3 describes the clipped objective used for our PPO baseline. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
3. MiniMax (2025). CISPO truncates importance weights and treats them as fixed multipliers on log probabilities. [MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585)

### Data and model

- We used the `main` configuration and drew training and final evaluation questions from the official train and test splits. [GSM8K dataset card](https://huggingface.co/datasets/openai/gsm8k)
- All methods started from the same model. [Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B)

### Implementation and experiment records

- Group sampling, advantages and grading follow the repository’s GRPO chapter. SC obtains differentiable target log probabilities through PyTRIO’s custom loss interface. [GRPO chapter](https://datawhalechina.github.io/agentic-rl-lab/en/experiments/grpo/) · [PyTRIO custom loss](https://docs.pytrio.com/guide/custom_loss)
- The four correction rules, reproduction commands and training metrics are available here. [Loss implementation](./loss.py) · [Quick start](./start.md) · [Public SwanLab runs](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/v1/zl9p4a/runs)
