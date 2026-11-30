# 在 CPU 上查看损失和梯度

用一组固定张量计算 IS、PPO 和 CISPO 的损失和梯度。

从仓库根目录执行以下命令。两个示例使用同样的五个输入：概率比分别为 `0.5、1.0、1.5、1.5、0.5`，优势分别为 `+1、+1、+1、−1、−1`。

这组输入覆盖裁剪区间下方、区间内和区间上方。

## 1. 用 PyTorch 查看损失和梯度

在 Linux x86_64 或 Apple Silicon 上，使用根项目的 CPU 环境安装依赖：

```bash
uv sync --locked
```

[torch_demo.py](torch_demo.py) 直接计算三种损失，并对当前 logprob 求导。下面运行两种归约，两次使用相同的裁剪参数：

```bash
uv run python experiments/loss-functions/local/torch_demo.py \
  --clip-low 0.8 --clip-high 1.2 --reduction sum &&
uv run python experiments/loss-functions/local/torch_demo.py \
  --clip-low 0.8 --clip-high 1.2 --reduction token_mean
```

## 2. 用 verl 查看损失和梯度

按[共用本地项目](../../../local/README.md)安装 verl 及其依赖。该项目需要 Linux x86_64 和 CUDA 环境，本节示例使用 CPU 计算损失。

[verl_demo.py](verl_demo.py) 调用 verl 的损失函数和配置类，在 CPU 上计算：

```bash
uv run --project local python experiments/loss-functions/local/verl_demo.py \
  --clip-low 0.8 --clip-high 1.2 --reduction sum &&
uv run --project local python experiments/loss-functions/local/verl_demo.py \
  --clip-low 0.8 --clip-high 1.2 --reduction token_mean
```

## 3. 查看输出

在 JSON 中查看 `value` 和 `gradient_wrt_logprob`。`value` 是归约后的损失，`gradient_wrt_logprob` 按输入顺序列出五个 token 的梯度。比较时使用相同的裁剪参数和归约方式，重点看哪些位置有梯度。

PyTorch 示例的损失值如下：

| `reduction` | IS | PPO | CISPO |
| --- | ---: | ---: | ---: |
| `sum` | -1.0 | -0.3999999999999999 | 2.0 |
| `token_mean` | -0.2 | -0.07999999999999999 | 0.4 |

`token_mean` 的损失和梯度都是 `sum` 的五分之一。比较两个示例时使用相同的裁剪区间和归约方式，不要求浮点输出逐位相同。两个示例都只打印 JSON，不写结果文件。

用默认裁剪区间时，观察第 3 和第 5 个 token。PPO 在这两处的梯度为零。CISPO 将裁剪后的概率比作为固定权重，梯度仍经过当前 logprob。公式见[章节说明](../readme.md)。

[losses.py](losses.py) 逐行对应章节公式：

- IS 用 `exp(current - old)` 修正策略概率。
- PPO 在原目标与裁剪后的目标中取较小值。
- CISPO 对裁剪后的概率比调用 `detach()`，再乘当前 logprob。

CISPO 的损失值依赖当前 logprob 本身，不能用它和 IS、PPO 的损失值比较更新方向。请比较 `gradient_wrt_logprob`。

## 4. 两种实现的差异

- PyTorch 示例先对逐 token 的损失求和或求均值，再做 autograd。verl 示例对 IS 显式调用 `agg_loss`，PPO 和 CISPO 则分别取 `compute_policy_loss_vanilla` 和 `compute_policy_loss_cispo` 返回值的第 0 项，作为已归约损失。两个示例都对当前 logprob 求导。
- 裁剪参数含义不同：章节用绝对上下界 `[clip_low, clip_high]`，verl 用 eps 形式的 `clip_ratio_low` / `clip_ratio_high`，代码里写 `clip_ratio_low = 1 - clip_low`、`clip_ratio_high = clip_high - 1`。
- verl 默认带 dual-clip 分支，示例用 `clip_ratio_c = float("inf")` 关闭，以比较普通 PPO。
- 归约参数是字符串：`--reduction sum` 映射为 `token-sum`，`token_mean` 映射为 `token-mean`。
