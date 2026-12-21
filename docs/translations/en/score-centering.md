# Reproducing Score Centering with PyTRIO: When the Sampler and Trainer Drift Apart, Where Do Gradients Go?

> [Quick start guide](./start.md) · [Training entry point](./train.py) · [SC and importance correction](./loss.py) · [Public SwanLab runs](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/v1/zl9p4a/runs) · [Paper](https://arxiv.org/abs/2609.20807) · [Authors' implementation](https://github.com/martin-marek/score-centering)

The inference engine produces answers, and the training engine uses those answers to update the model. The paper's authors ran an experiment in which they added a fixed noise to the sampler's weights only. With small noise, the best training curves nearly overlapped; as the noise increased, some methods could still learn at first, but their reward dropped later in training. In the strongest noise setting of Figure 3 in the paper, the methods that kept training stably all used Score Centering (SC). With the same reward function, why does changing the model that produces answers also change the update direction?

This chapter scores GSM8K final answers for correctness just like the GRPO chapter, but creates mismatch in a way that is easier for readers to reproduce: the trainer keeps updating while the sampler keeps using an older set of weights for several more rounds. Here is what we actually observed. After short training, CISPO answered 60 out of 64 questions correctly, and adding SC gave 56. With a longer sync interval, the SC validation curve dropped by at most 1 question from its peak, versus at most 4 for CISPO; yet on a fresh held-out set of 128 questions, CISPO still answered 2 more questions correctly. To understand both sets of numbers, we first need to see what SC subtracts from the gradient.

## How does a response change the probability of the next token?

Ask the model to answer the same question 8 times. If only 2 answers are correct, the average reward is $2/8=0.25$. Subtracting this average from each response's reward gives its **advantage** $A$. Correct responses get $+0.75$ and incorrect ones get $-0.25$. This chapter assigns this number to every generated token in that response. How to change the model so that it is more likely to generate a particular token comes down to the **score**.

Write the text already produced as the prefix $h$, any token that could come next as $v$, and the token actually sampled as $y$. Keep two probabilities apart: $q_v=q(v\mid h)$ is the probability that **the sampler producing the answer** draws $v$ at this position, and $p_v=p_\theta(v\mid h)$ is the probability that **the trainer at this moment** assigns to the same candidate. $\theta$ denotes the trainable parameters of the trainer right now. Every equation below fixes the same prefix.

$$
s_y=\nabla_\theta\log p_\theta(y\mid h),\qquad
\text{这个位置对未加权策略梯度的贡献}=A \cdot s_y .
$$

Think of $\log p_y$ as elevation on a map and the current parameters as where you are standing. $s_y$ is the uphill arrow under your feet: take a small step along it, and the model becomes more likely to write $y$ here next time. $A$ decides whether to walk along the arrow or against it, and scales the step. Walk along it for a correct answer and against it for a wrong one; if two responses happen to have the same score at some position, the correct response pushes three times as hard there as the incorrect one. An actual update sums the contributions from different positions.

![Same slope and starting point. In the left panel the figure walks uphill to the right, and in the right panel downhill to the left. The blue score arrows point right in both; the orange gradient contributions are +0.75 times and -0.25 times the score.](./images/advantage-and-score.png)

The figure draws only one parameter direction. Both panels fix the same prefix and the same word, so the blue $s_y$ is identical. The orange $A \cdot s_y$ is drawn along the parameter axis: pointing right on the left with length $3/4$ of the blue arrow, and pointing left on the right with length $1/4$ of the blue arrow. They represent one token's contribution to the gradient; the actual parameter step also depends on the optimizer and learning rate.

## Why can giving +1 every time still push the model further off course?

Temporarily remove the group-mean subtraction and multiply the score directly by a reward of $+1$, looking at just this term on its own. Suppose there are only two tokens, A and B (labeled token A and B in the figure, where the letters are just token names), and the trainer assigns token A probability 0.6 while the sampler draws A with probability 0.8. Adjust only the logit of A, that is, A's score before softmax. Along this direction, the score when A is drawn is $1-0.6=+0.4$, and when B is drawn it is $0-0.6=-0.6$.

![Two candidates under the same prefix. The trainer determines the raw score, and averaging over the sampler's probabilities gives +0.2. After subtracting +0.2 from each, the weighted mean returns to zero.](./images/score-centering-intuition.png)

When sampling from the trainer's own probabilities, the average is $0.6\times0.4+0.4\times(-0.6)=0$. When sampling from the sampler's probabilities, the average is instead $0.8\times0.4+0.2\times(-0.6)=+0.2$. Tokens A and B get the same reward, yet merely because A is drawn more often, the trainer on average keeps raising A's probability. The paper calls this component of the update that is unrelated to task quality drift.

**How does Score Centering change this?** First compute the average score the sampler would give at this position, then subtract it from the score of the token actually sampled. $\bar s=\sum_v q_v s_v$ sums the scores of all candidates weighted by their sampling probabilities, and $\mathbb E_q$ denotes taking the expectation under this sampling distribution:

$$
g_{\mathrm{SC}}=A(s_y-\bar s),\qquad
\mathbb E_q[A(s_y-\bar s)]=\mathrm{Cov}_q(A,s_y).
$$

In the figure, we only need to subtract 0.2 from A and B to get $+0.2$ and $-0.8$. Multiplied by a constant signal, the average update is exactly zero; when the advantage varies across responses, the covariance on the right keeps the part where advantage and token direction vary together. What we compute here is over which words can come next **under the same prefix**. GRPO subtracts the average reward of **eight complete responses to the same question**; the two mean subtractions act in different places. In the implementation we only get the sampler's Top-8, so centering is also approximate.

## From IS, PPO, and CISPO to Score Centering

### IS reweights old data

Write the probability ratio as $r_y=p_y/q_y$. Suppose a word had only a 10% probability under the old sampler and now has 30% under the current trainer; then $r_y=3$, and drawing it counts as three shares this time. The per-token update direction of IS is $A \cdot r_y s_y$. If the sampling distribution covers every possible word under the same prefix and the ratios are exact, then under a constant signal $\mathbb E_q[r_y s_y]=\sum_v p_v s_v=0$. In practice only a finite number of responses are sampled, and a few high-weight words can dominate an update.

### PPO slows down tokens that have already reached the target

We use the PPO clipped objective from the GRPO example. Let $\epsilon$ be the allowed magnitude of ratio movement on either side of 1, and $\mathrm{clip}$ restrict the ratio to the given interval. At each generated position, PPO maximizes

$$
\min\left(r_y A, \mathrm{clip}(r_y,1-\epsilon,1+\epsilon) A\right).
$$

Consider a response with $A>0$: if $r_y$ has already exceeded the upper bound, raising this word's probability further no longer increases this term of the objective. For a response with $A<0$, once the ratio is already below the lower bound, pushing its probability down further brings no more gain to this term. This chapter keeps group advantages and directly calls the same `forward_backward(..., loss_fn="ppo")` used elsewhere in the repo; we divide the advantages passed in by the total number of generated tokens in the batch to align the normalization convention with this chapter's custom losses. [GRPO's PPO entry point](../grpo/01-demo-sync.py) · [This chapter's training entry point](./train.py)

### CISPO caps large weights

Continuing the example above, the probability ratio is 3 while the cap in this chapter is 2. CISPO multiplies this word's score by 2, so there is still an update. Written as a formula it is $A \cdot w_y s_y$, where $w_y=\min(r_y,2)$. In code $w_y$ is treated as a fixed weight, and gradients flow only through the trainer's $\log p_y$. The original paper calls this one-sided truncation rule TIS; the code and SwanLab keep `tis`, while this chapter follows the GRPO chapter's name CISPO. The repo example defaults to a cap of 4, whereas here we use 2. [Repo CISPO implementation](../grpo/01-demo-sync.py) · [This chapter's loss function](./loss.py)

### With SC added, which mean is subtracted?

With SC alone, we subtract the mean of the raw score, $\sum_v q_v s_v$. With SC added to CISPO, the sampled word already carries a weight, so we must put **each candidate's own weight** inside the sum:

$$
g_{\mathrm{CISPO+SC}}= A\left(w_y s_y-\sum_v q_v w_v s_v\right).
$$

This way, even when several candidates trigger clipping, we subtract the average direction left after clipping over the full distribution. That is the difference between the `sc` and `tis-sc` branches in the code.

## How does a batch of responses become one PyTRIO update?

![Closed loop of GSM8K training: group scoring, sampler readback of Top-8, trainer computing the custom loss, and refreshing the sampler snapshot at set intervals.](./images/score-centering-rollout.png)

1. **Sampling and scoring.** Each batch takes 4 GSM8K training problems and generates 8 responses per problem with the same sampler snapshot, keeping the true tokens and their logprobs at that moment. We reconstruct the prompt Qwen3.5-4B actually received in the original experiment records; for scoring we take the last `\boxed{…}`, normalize it, and compare with the ground-truth answer. Correct answers get 1 point and everything else 0. For example, if 2 of 8 responses are correct, those two get advantage $1-2/8=0.75$ and the other six get $-0.25$. Groups where all answers are correct or all wrong are skipped, and the optimizer is not called when the whole batch has no signal. [Sampling code](./rollout.py) · [Prompt template](./prompt-template.json) · [Scoring function](./reward.py)
2. **Recovering candidates under the same prefix.** IS, PPO, and CISPO only use the tokens actually sampled. The two SC groups also need to know which tokens could originally have been generated at the same position, so we ask **the snapshot that generated the responses** to read back "problem + original response" and use `topk_prompt_logprobs` to get the 8 candidates at each generation position along with their $\log q_v$. When computing probability ratios for sampled tokens we still use the $\log q_y$ saved at generation time; sampling temperature is 1 and top-p is 1. [Top-K readback](./rollout.py)
3. **Having the trainer compute differentiable scores for the same candidates.** A PyTRIO custom loss returns one target logprob per input position. The code fixes the model input as "problem + response with its last token removed", puts the actually generated token in the first target column, and places the candidate IDs at the same position into the next eight columns in order. All nine columns share the input prefix and differ only in the target. The two SC groups take $\log p$ over the generated span and call `forward_backward_custom` to get gradients. PPO sends only one target column and additionally passes the sampling-time logprobs and advantages, with zero advantage on the prompt part. All five groups update LoRA with Adam at rank 32 and learning rate $4\times10^{-5}$. [Datum and training entry point](./train.py)
4. **Refreshing the sampler according to the experiment setting.** The first round refreshes every 4 sampling rounds; the stress runs refresh every 16 **actual parameter updates**. The two counters diverge on zero-advantage batches. Validation uses a snapshot exported from the current trainer; the snapshot used for the next batch of rollouts still refreshes on the original schedule. [Stress-run entry point](./staleness_trial.py)

### Where does the probability outside Top-8 go?

Write the eight candidates as $H$. The implementation keeps their original probabilities and approximates the remaining mass with the trainer's tail distribution. Let $\rho=(1-\sum_{v\in H}q_v)/(1-\sum_{v\in H}p_v)$; then each tail candidate approximately satisfies $q_v\approx\rho p_v$. Using $\sum_v p_v\nabla\log p_v=0$, the expected score of SC can be written as a sum over the head only, so we only need to backpropagate through the logprobs of the eight candidates. The corresponding single-token loss is

$$
L_{\mathrm{SC}}=-A\left[\log p_y-
\sum_{v\in H}\mathrm{sg}(q_v-\rho p_v)\log p_v\right].
$$

Here $\mathrm{sg}$ denotes stop-gradient. For CISPO + SC, the head coefficients become $\min(p_v,2q_v)-\min(1,2\rho)p_v$ and the sampled term becomes $\mathrm{sg}(w_y)\log p_y$. These two formulas correspond to `token_objective`'s `sc` and `tis-sc` branches. You can first run a small-vocabulary test locally, matching autodiff against gradients summed explicitly over candidates, before launching cloud training. [Loss function](./loss.py) · [Gradient test](./test_loss.py)

## First-round experiments: how many of the same 64 questions does each of five methods answer correctly?

To try it yourself, run the minimal experiment with three groups: SC alone, CISPO + SC, and CISPO. Run the commands below from the repository root. On the first run, sync the environment and log in first; the scripts download GSM8K automatically. Each of the three groups samples for 20 rounds and is automatically evaluated on the same 64 questions after training.

```shell
uv sync --frozen
uv run --frozen trio login
uv run --frozen swanlab login
uv run --frozen python experiments/score-centering/train.py --method sc
uv run --frozen python experiments/score-centering/train.py --method tis-sc
uv run --frozen python experiments/score-centering/train.py --method tis
```

These three groups cost **¥10.20** in total on PyTRIO this time. Broken down by PyTRIO service sessions, SC alone cost ¥5.07 for training and ¥0.07 for final evaluation, CISPO + SC cost ¥3.98 and ¥0.06, and CISPO cost ¥0.97 and ¥0.05. Training together cost **¥10.02** and final evaluations cost **¥0.18**. Training curves are on SwanLab, and per-question results are saved in `outputs/` in this chapter. Once all three groups finish, you can directly use CISPO as the reference and count how many questions flipped from wrong to right and from right to wrong after adding SC. [Per-question comparison commands](./start.md)

The first round starts from Qwen3.5-4B with training seed 42. All five groups sample for 20 rounds in the same question order and decode greedily on the same 64 GSM8K test questions with at most 384 generated tokens. PPO is an additional control run under the same settings. Each group's trajectories are generated by its own sampler, so the number of effective updates differs.

| Method | Correct | Accuracy | Effective updates | Training loop time |
|---|---:|---:|---:|---:|
| Base | 53/64 | 82.81% | 0 | — |
| IS | 57/64 | 89.06% | 12 | 554 s |
| PPO | 56/64 | 87.50% | 15 | 231 s |
| CISPO | 60/64 | 93.75% | 14 | 625 s |
| SC | 58/64 | 90.63% | 15 | 725 s |
| CISPO + SC | 56/64 | 87.50% | 16 | 712 s |

CISPO had the best final result in this round: 7 more correct answers than Base and 4 more than CISPO + SC. After pairing by question, CISPO and CISPO + SC both answered 55 correctly and both missed 3; 5 were answered correctly only by CISPO and 1 only by CISPO + SC. PPO and CISPO + SC both scored 56/64. Compared question by question with Base, PPO got 3 more right and kept every answer Base already had right; CISPO + SC got 5 more right while losing 2. PPO's training loop took 231 seconds and cost ¥1.17; final evaluation took another 56 seconds and cost ¥0.08. [PPO training record](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/runs/mksqcr2q) · [PyTRIO pricing](https://pytrio.cn/home/pricing)

![Number of questions answered correctly by Base and the five trained models on the same 64 questions. Bars start at zero and show the exact counts on top.](./images/round1-accuracy.png)

SC alone was also given a final evaluation. It answered **58** of the same 64 questions correctly, keeping all 53 that Base originally got right and getting 5 more right. Here 58/64 is the result for SC alone, while 56/64 is the result of adding SC to CISPO. [First-round record for SC alone](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/runs/u3vrkqxf)

That said, the first round used only one training seed and only 64 test questions. A 4-question gap is worth recording, but cannot be extrapolated directly into a stable algorithm ranking.

## Stress experiment: widening the gap between two syncs

In the first round, adding SC answered 4 fewer questions correctly. Looking only at these 64 questions, we cannot tell whether SC does not help on this task or whether the two policies simply stayed very close during short training. The second round first measures the mismatch, then picks a refresh interval that genuinely separates the probability ratios, and compares CISPO, SC alone, and CISPO + SC. The pair of CISPO and CISPO + SC answers "with truncation correction already in place, how much does centering add?"; SC alone shows how it performs using centering only.

### Fix the responses first, then measure how far the sampler lags

Independently hold out 24 calibration problems from the GSM8K training split, generate 8 responses per problem with the initial sampler, giving 192 responses and 45,470 tokens. Keep this batch of responses and pass it to trainers that have completed 0, 7, 8, 15, and 16 updates to score again. Neither the prefixes nor the sampled tokens change, so changes in probability ratios now reflect how far the trainer has moved.

![Bar comparison across the five staleness settings. Left: mean log-probability difference per problem; middle: P99 probability ratio over all sampled tokens; right: mean fraction above the clipping cap per problem.](./images/staleness-calibration.png)

Look at the middle panel: the 99th percentile (P99) of $p/q$ is **1.090** at lag 0, **1.419** at lag 7, and **1.670** at lag 15. In the right panel, the fractions with $p/q>2$ at those three settings are 0, 0.293%, and 0.607%, respectively. In the left and right panels we first average within each problem and then average equally over the 24 problems; the middle panel pools all sampled tokens to compute quantiles. Refreshing every 8 updates means the sampler lags by at most 7 updates before the next refresh; refreshing every 16 means at most 15. Both settings show measurable differences, and we choose the latter for the stress experiment. [Calibration script](./staleness_calibration.py)

## Which metrics matter most during training?

The stress setting uses seed 31415 and refreshes the sampler every 16 effective updates. SwanLab logs by sampling batch, whereas the figures below align by effective update count. To reach the 64th update, CISPO used 81 sampling batches, SC alone used 88, and CISPO + SC used 95. Sampling produces a parameter update only when it yields nonzero advantages. [CISPO](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/runs/ap9fvh6i) · [CISPO + SC](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/runs/cm70fsry) · [SC](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/runs/cnnhujpy)

| Metric | What question does it answer? |
| --- | --- |
| `train/reward` | Of the responses sampled in this batch, how many were correct? |
| `train/zero_group_fraction` | For how many problems were all eight responses all correct or all wrong, giving no group advantage? |
| `train/effective_updates` | Up to this point, how many times has the optimizer actually updated? |
| `train/sampler_lag` | When generating this batch of responses, by how many updates did the sampler's weights lag behind the trainer? |
| `train/ratio_p99` | Among tokens in the responses used for the update, below what value do 99% of generated-token probability ratios $p/q$ lie? |
| `train/ratio_above_cap` | Of these tokens, what fraction actually exceeded CISPO's weight cap of 2? |
| `validation/accuracy` | Answering the same 32 validation questions with the current weights, how many are correct? Measured every 4 effective updates, with each question worth 3.125 percentage points. |

Read the two panels of the figure below together. The P99 of all three groups is below 2, yet the lower panel is nonzero: a small number of tokens still cross the threshold. CISPO and CISPO + SC clip weights here; SC alone has no clipping, so that curve only tracks the tail of the probability ratios.

![Probability ratio P99 (top) and fraction of tokens exceeding the CISPO cap of 2 (bottom) per effective update during stress training.](./images/round2-training-ratios.png)

## Validation drops less, but does it answer more new questions correctly?

![Each group is evaluated every four effective updates on the same 32 validation questions; each line includes the pre-update baseline and step 64, for 17 points in total.](./images/round2-validation.png)

CISPO answered 30 questions correctly at update 28 and fell to 26 at update 36, dropping at most **4 questions** from its earlier peak. CISPO + SC dropped by at most **1 question** across these 17 points. But averaging the whole curve over steps (trapezoidal integral divided by 64), CISPO's accuracy is **90.23%** and CISPO + SC's is **83.98%**. Looking only at the final point reverses the order again: 28/32 and 30/32, respectively. SC alone had a step-averaged accuracy of **86.23%**, peaking at 30 questions before dropping to 27, a maximum drawdown of **3 questions**. What we measured here is the size of the drop in validation accuracy; gradient drift itself was not measured directly.

| Method | Original 64 test questions | Freshly held-out 128 test questions |
|---|---:|---:|
| CISPO | 60/64 (93.75%) | 122/128 (95.31%) |
| SC | 59/64 (92.19%) | 120/128 (93.75%) |
| CISPO + SC | 56/64 (87.50%) | 120/128 (93.75%) |

On the new test set, CISPO and CISPO + SC both answered 117 questions correctly and both missed 3. Among the remaining 8 questions, 5 were answered correctly only by CISPO and 3 only by CISPO + SC. Adding SC did flip some originally wrong answers to right, but lost more than it gained, for a net difference of 2 questions. SC alone and CISPO + SC both scored 120/128, yet each had 4 questions that only it answered correctly.

### Why wasn't the final score higher with SC added?

First look at how much room clipping has to act. For a fixed prefix, exact IS satisfies $\sum_v q_v r_v s_v=0$. Only when CISPO compresses weights above 2 down to 2 is there a remaining average direction that needs centering. In the two stress runs, the fraction of tokens with $p/q>2$ was only **0.65% and 0.40%** even at the **highest single batch**. Delayed syncing did amplify the mismatch, but tokens triggering clipping remained rare. The logs also lack the magnitude and direction of each such token's gradient, so this fraction can only explain why extra gains might be limited; it cannot by itself compute how much drift SC corrected.

Next consider training length and problem difficulty. The first round sampled only 20 rounds, and the stress setting ran only 64 effective updates. The original paper cares about bias accumulating over many updates; we observed only a segment of that process. On the other hand, Base already answered 53 of the original 64 questions correctly, and CISPO in the stress setting missed only 6 of the new 128 questions. For a combination method to reach a higher final score, it has to rescue wrong answers while also keeping the ones already right. This time it rescued 3 and lost 5. Short training and a high starting accuracy are both conditions to keep in mind when interpreting these results, and no control run yet attributes the two-question gap to one of them over the other.

## What are the boundaries of this reproduction?

First, we trained Qwen3.5-4B with LoRA on GSM8K and created mismatch only by delaying sampler snapshot refreshes. The stress setting refreshes every 16 effective updates, with a maximum lag of 15 before refresh. The original paper also studied fixed weight noise and quantization; here we read back only Top-8 of the sampling distribution and did not separately measure the effect of Top-128. [Original paper §4.1, §5.2–5.3](https://arxiv.org/abs/2609.20807)

Second, SC alone completed final evaluation in the first round. The stress setting initially focused its budget on CISPO and CISPO + SC; SC alone saved training weights, the optimizer, and the position in the next batch of training questions at update 16, then resumed from that checkpoint to 64 effective updates, and completed final evaluation on the same 64 original questions and 128 new questions as the other two groups. Training and validation for the first 16 steps follow the original records. [Stress-run record for SC alone](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/runs/cnnhujpy)

Third, each round used one training seed per run. The three stress groups all updated 64 times, but used different numbers of sampling batches. On the same 32 validation questions before updating, SC alone answered 24 correctly while the other two each answered 26. This starting difference matters when comparing absolute curve heights. Maximum drawdown comes from 17 fixed evaluations and reflects answer changes among these observed points. Neither a single training run nor these 32 validation questions are enough to tell which method would be more stable with another seed or longer training.

## Summary

GRPO computes advantages $A$ from multiple responses to the same question, telling the model which responses to encourage or suppress. SC asks one step further: under this prefix, if the model simply keeps sampling by the sampler's habits, where does that push the parameters on average? Subtracting this average direction from the actual token's score and multiplying by the advantage gives SC's update. When combined with CISPO, each candidate token must first be multiplied by its own clipped weight before taking the average.

In this short GSM8K training, SC alone improved from Base's 53/64 to 58/64. After widening the sync interval and training to 64 effective updates, SC alone and CISPO + SC both answered 120/128 on new questions, while CISPO answered 122/128. Their validation curves dropped at most 3, 1, and 4 questions, respectively, from their earlier peaks. To read this experiment, look at drawdown across the whole validation curve, and look at per-question gains and losses on the same set of questions for answering performance. [Quick start and offline recomputation](./start.md)

## References

### Paper and authors' implementation

1. Martin Marek and Max Ryabinin, 2026. Section 5 compares training performance under different mismatch conditions, and Appendix A.2 gives the correction term when combining SC with importance sampling. [Score Centering Stabilizes Off-policy Reinforcement Learning](https://arxiv.org/abs/2609.20807) · [Authors' code](https://github.com/martin-marek/score-centering)
2. John Schulman et al., 2017. The clipped objective used by the PPO control group in the main text is given in Section 3 of the paper. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
3. MiniMax, 2025. CISPO truncates importance weights and then multiplies the logprob by them as fixed weights. [MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585)

### Data and model

- The dataset uses the `main` configuration of GSM8K, with training and final evaluation drawn from the official training and test splits, respectively. [GSM8K dataset card](https://huggingface.co/datasets/openai/gsm8k)
- All training groups share the Qwen3.5-4B base model. [Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B)

### Implementation and experiment records in this chapter

- See the GRPO chapter for background on sampling multiple responses to the same question and group advantages; this chapter implements scoring in its own directory, and differentiable logprobs for SC are obtained through PyTRIO's custom loss interface. [GRPO chapter](../grpo/readme.md) · [PyTRIO custom loss](https://docs.pytrio.com/guide/custom_loss)
- See [this chapter's loss function](./loss.py), [quick start](./start.md), and [public SwanLab records](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/v1/zl9p4a/runs) for the four correction rules, reproduction commands, and step-by-step training metrics, respectively.
