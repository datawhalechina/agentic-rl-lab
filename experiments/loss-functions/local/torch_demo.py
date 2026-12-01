"""打印 IS、PPO、CISPO 的损失和对 current logprob 的梯度。

从仓库根目录运行，在 CPU 上计算：
uv run python experiments/loss-functions/local/torch_demo.py
"""

import losses


def main():
    """用固定张量计算三个 PyTorch 损失，并打印归约值与梯度。"""
    args = losses.arguments()
    current, old, advantages = losses.example_tensors()
    terms = losses.token_losses(
        current, old, advantages, low=args.clip_low, high=args.clip_high
    )
    result = {
        name: values.sum() if args.reduction == "sum" else values.mean()
        for name, values in terms.items()
    }
    losses.report(result, current)


if __name__ == "__main__":
    main()
