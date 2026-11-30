"""三个损失公式的逐 token 写法。"""

import argparse
import json

import torch


def token_losses(current, old, advantages, *, low=0.8, high=1.2):
    """返回三种损失各自的逐 token 项，保留对当前 logprob 的梯度。"""
    # 旧策略与优势来自固定的 rollout，只有当前策略参与反向传播。
    ratio = (current - old.detach()).exp()
    advantages = advantages.detach()
    clipped = ratio.clamp(low, high)
    return {
        "importance_sampling": -ratio * advantages,
        "ppo": -(ratio * advantages).minimum(clipped * advantages),
        # stop_gradient：clipped ratio 只作为系数，梯度只经过 current。
        "cispo": -clipped.detach() * advantages * current,
    }


def example_tensors():
    """构造固定的概率比和正负优势，使例子覆盖裁剪区间内外。"""
    old = torch.tensor([[-2.0, -2.0, -2.0, -2.0, -2.0]], dtype=torch.float64)
    ratios = torch.tensor([[0.5, 1.0, 1.5, 1.5, 0.5]], dtype=torch.float64)
    current = (old + ratios.log()).requires_grad_()
    advantages = torch.tensor([[1.0, 1.0, 1.0, -1.0, -1.0]], dtype=torch.float64)
    return current, old, advantages


def report(losses, current):
    """以 JSON 输出每个标量损失及其对当前策略逐 token logprob 的梯度。"""
    rows = []
    for name, loss in losses.items():
        (gradient,) = torch.autograd.grad(loss, current, retain_graph=True)
        rows.append(
            {
                "loss": name,
                "value": float(loss.detach()),
                "gradient_wrt_logprob": gradient.tolist()[0],
            }
        )
    print(json.dumps(rows, ensure_ascii=False, indent=2))


def arguments():
    """解析归约方式和裁剪区间，并检查区间包含概率比 1。"""
    parser = argparse.ArgumentParser(
        description="用一组固定张量比较三个损失与梯度"
    )
    parser.add_argument("--clip-low", type=float, default=0.8)
    parser.add_argument("--clip-high", type=float, default=1.2)
    parser.add_argument("--reduction", choices=("sum", "token_mean"), default="sum")
    args = parser.parse_args()
    if not 0 <= args.clip_low <= 1 <= args.clip_high:
        parser.error("需要 0 <= clip-low <= 1 <= clip-high")
    return args
