"""Render the chapter's audited experiment snapshot (2026-12-03).

Run from the repository root:
    uv run python experiments/gigpo/images/plot_report.py

Only aggregate counts are embedded here, not trajectories or private logs.
GiGPO counts come from the local trajectory / training-trace audit described
in readme.md. Historical GRPO values come from the original ALFWorld chapter:
https://datawhalechina.github.io/agentic-rl-lab/experiments/alfworld/
This script redraws the documented snapshot; it does not evaluate new runs.
Install a CJK font (e.g. Noto Sans CJK SC) to render Chinese labels.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.ticker import PercentFormatter
import numpy as np

OUTPUT = Path(__file__).resolve().parent
BLUE, TEAL, PURPLE, ORANGE = "#315dde", "#087f8c", "#8c52b5", "#d47726"
INK, MUTED, GRID = "#18263b", "#59677b", "#e3e8ef"
LIGHT = "#f2f5fb"

# Each tuple is (checkpoint, seen wins, unseen wins, seen invalid, unseen invalid,
#                failures ending with trajectory_too_long).
EVALUATION = [
    (20, 75, 76, 558, 835, 121),
    (40, 83, 78, 440, 771, 111),
    (60, 78, 74, 554, 812, 120),
    (80, 82, 76, 480, 747, 114),
]
SEEN_GAMES, UNSEEN_GAMES = 140, 134
TOTAL_GAMES = SEEN_GAMES + UNSEEN_GAMES
HISTORICAL_GRPO = {40: (150, 0.0237), 80: (156, 0.0880)}
# Seen and unseen wins inferred from the published rates and split sizes.
HISTORICAL_SPLIT_WINS = {40: (80, 70), 80: (77, 79)}
TASKS = [
    ("拿起并放置一个物体", "pick_and_place_simple", 24, 21, 22),
    ("在灯光下查看物体", "look_at_obj_in_light", 18, 8, 9),
    ("清洗后放置", "pick_clean_then_place_in_recep", 31, 10, 11),
    ("加热后放置", "pick_heat_then_place_in_recep", 23, 12, 9),
    ("冷却后放置", "pick_cool_then_place_in_recep", 21, 17, 15),
    ("放置两个同类物体", "pick_two_obj_and_place", 17, 10, 10),
]
REUSE = {
    "steps": 109511,
    "matched_steps": 100946,
    "cross_trajectory_steps": 99906,
    "nonzero_micro_steps": 95439,
    "trajectories": 5120,
    "trajectories_with_nonzero_micro": 5120,
    "trajectories_with_noninitial_micro": 5113,
    "macro_zero_but_micro_nonzero_trajectories": 149,
}


def configure():
    available = {f.name for f in font_manager.fontManager.ttflist}
    candidates = ["Noto Sans CJK SC", "PingFang SC", "Hiragino Sans GB",
                  "Microsoft YaHei", "WenQuanYi Zen Hei", "SimHei"]
    fonts = [name for name in candidates if name in available]
    if not fonts:
        raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC first.")
    plt.rcParams.update({
        "font.family": [fonts[0], "DejaVu Sans"],
        "font.size": 11.5, "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.titlepad": 15, "axes.labelcolor": MUTED, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": GRID, "axes.spines.top": False,
        "axes.spines.right": False, "axes.axisbelow": True,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "svg.fonttype": "path",
        "axes.unicode_minus": False,
    })


def heading(fig, title, subtitle):
    fig.text(.045, .965, title, fontsize=20, weight="bold", va="top")
    fig.text(.045, .907, subtitle, fontsize=11, color=MUTED, va="top")


def footer(fig, text):
    fig.text(.045, .035, text, fontsize=10, color=MUTED, va="bottom", linespacing=1.65)


def save(fig, name):
    for extension in ("png", "svg"):
        fig.savefig(OUTPUT / f"{name}.{extension}", dpi=180)
    plt.close(fig)
    print(f"Saved {name}.png / .svg")


def checkpoint_axis(ax, ylabel, ylim):
    ax.set(xticks=[20, 40, 60, 80], xlim=(15, 85), ylim=ylim,
           xlabel="训练迭代数（checkpoint）", ylabel=ylabel)
    ax.grid(axis="y", color=GRID)


def plot_checkpoints():
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.7))
    fig.subplots_adjust(left=.085, right=.96, bottom=.16, top=.79, hspace=.57, wspace=.28)
    heading(fig, "GiGPO：四个 checkpoint 的固定集评测",
            "每个 checkpoint 覆盖 140 个 seen + 134 个 unseen 游戏；每个游戏采样 1 条轨迹")
    steps, seen, unseen, seen_invalid, unseen_invalid, _ = np.array(EVALUATION).T
    wins = seen + unseen
    invalid = (seen_invalid + unseen_invalid) / TOTAL_GAMES
    rewards = wins / TOTAL_GAMES - .1 * invalid
    ax = axes[0, 0]
    ax.set_title("总体成功率", loc="left")
    checkpoint_axis(ax, "成功率（%）", (50, 64))
    ax.plot(steps, 100 * wins / TOTAL_GAMES, "o-", color=BLUE, lw=2.2, ms=6)
    for x, w in zip(steps, wins):
        ax.annotate(f"{100*w/TOTAL_GAMES:.2f}%\n{w}/274", (x, 100*w/TOTAL_GAMES),
                    xytext=(0, 10), textcoords="offset points", ha="center", fontsize=10)
    ax = axes[0, 1]
    ax.set_title("Seen 与 Unseen", loc="left")
    checkpoint_axis(ax, "成功率（%）", (50, 64))
    for values, denom, color, label, offset in [
        (seen, SEEN_GAMES, TEAL, "Seen（140 局）", 10),
        (unseen, UNSEEN_GAMES, PURPLE, "Unseen（134 局）", -19),
    ]:
        rates = 100 * values / denom
        ax.plot(steps, rates, "o-", label=label, color=color, lw=2, ms=5)
        for x, rate in zip(steps, rates):
            label_offset = (-19 if label.startswith("Seen") else 10) if x == 20 else offset
            ax.annotate(f"{rate:.2f}", (x, rate), xytext=(0, label_offset),
                        textcoords="offset points", ha="center", fontsize=9.5, color=color)
    ax.legend(loc="upper center", frameon=False, ncols=2, fontsize=9.5, handlelength=1.3)
    for ax, values, title, label, limits, fmt, color in [
        (axes[1, 0], rewards, "带非法动作惩罚的 reward", "平均 reward", (0, .20), ".4f", BLUE),
        (axes[1, 1], invalid, "每局非法动作", "平均次数", (0, 6.3), ".2f", ORANGE),
    ]:
        ax.set_title(title, loc="left")
        checkpoint_axis(ax, label, limits)
        ax.plot(steps, values, "o-", color=color, lw=2.2, ms=6)
        for x, y in zip(steps, values):
            ax.annotate(format(y, fmt), (x, y), xytext=(0, 11),
                        textcoords="offset points", ha="center", fontsize=10)
    footer(fig, "单训练 seed / 单评测 seed，均为 42。连线只连接已测 checkpoint，不表示中间每轮都进行了评测。\n"
                "Step 20 的 seen 复用早期完整记录，unseen 为补测；成功率面板从 50% 起显示，便于观察小幅变化。")
    save(fig, "checkpoint_evaluation")


def plot_historical_comparison():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    fig.subplots_adjust(left=.085, right=.96, bottom=.24, top=.74, wspace=.28)
    heading(fig, "与原 ALFWorld 章节的历史 GRPO 结果对照",
            "历史参考：未在本实现下重跑 GRPO；差异不能单独归因于算法")
    rows = [row for row in EVALUATION if row[0] in HISTORICAL_GRPO]
    grpo_success = [100 * HISTORICAL_GRPO[row[0]][0] / TOTAL_GAMES for row in rows]
    gigpo_success = [100 * (row[1] + row[2]) / TOTAL_GAMES for row in rows]
    grpo_rewards = [HISTORICAL_GRPO[row[0]][1] for row in rows]
    gigpo_rewards = [(row[1]+row[2]-.1*(row[3]+row[4]))/TOTAL_GAMES for row in rows]
    x = np.arange(len(rows))
    for ax, historical, current, title, ylabel, limit, fmt in [
        (axes[0], grpo_success, gigpo_success, "总体成功率", "成功率（%）", 78, ".2f"),
        (axes[1], grpo_rewards, gigpo_rewards, "平均 reward", "平均 reward", .205, ".4f"),
    ]:
        ax.set_title(title, loc="left")
        ax.set(xticks=x, xticklabels=["Step 40", "Step 80"], ylabel=ylabel, ylim=(0, limit))
        ax.grid(axis="y", color=GRID)
        for offset, vals, color in [(-.19, historical, ORANGE), (.19, current, BLUE)]:
            bars = ax.bar(x+offset, vals, width=.32, color=color, zorder=3)
            ax.bar_label(bars, labels=[format(v, fmt) for v in vals], padding=5, fontsize=11)
    for j, row in enumerate(rows):
        delta = row[1]+row[2]-HISTORICAL_GRPO[row[0]][0]
        axes[0].text(j, 71, f"+{100*delta/TOTAL_GAMES:.2f} 个百分点 · +{delta} 局",
                     ha="center", fontsize=10.5, color=BLUE)
    fig.legend(handles=[Patch(color=ORANGE, label="原章节 GRPO（历史）"),
                        Patch(color=BLUE, label="本次 GiGPO")],
               loc="lower center", bbox_to_anchor=(.5, .12), ncols=2, frameon=False)
    footer(fig, "均按 274 局计算；百分点差值由成功局数计算。仅单 seed；历史游戏顺序与运行实现未完全对齐。")
    save(fig, "historical_grpo_comparison")


def plot_split_comparison():
    fig, ax = plt.subplots(figsize=(12, 8.2))
    fig.subplots_adjust(left=.205, right=.725, bottom=.15, top=.78)
    heading(fig, "GiGPO 在 ALFWorld 四个 checkpoint 上的成功率",
            "每次评测覆盖 140 个 Seen 游戏和 134 个 Unseen 游戏。历史 GRPO 只公布了第 40、80 步的分项结果。")
    group_spacing = 2.3
    first_y = 1 + group_spacing * (len(EVALUATION) - 1)
    ax.set(xlim=(50, 62), ylim=(-.6, first_y+.6), yticks=[], xticks=np.arange(50, 63, 2))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="x", color=GRID, linestyle="--")
    ax.spines["left"].set_visible(False)
    row_coords = ax.get_yaxis_transform()
    for position, label in [(-.23, "训练步数"), (-.078, "评测集"),
                            (1.115, "成功局数差"), (1.345, "成功率差（百分点）")]:
        ax.text(position, 1.05, label, transform=ax.transAxes, ha="center",
                va="center", color=MUTED, fontsize=11)
    for group, row in enumerate(EVALUATION):
        step = row[0]
        historical = HISTORICAL_SPLIT_WINS.get(step)
        y_top = first_y - group_spacing * group
        if group:
            divider = y_top + (group_spacing - 1) / 2
            ax.plot([-.30, 1.48], [divider, divider], transform=row_coords,
                    color=GRID, clip_on=False)
        ax.text(-.23, y_top-.5, f"Step {step}", transform=row_coords,
                va="center", ha="center", fontsize=13, weight="bold")
        for index, (label, n) in enumerate([("Seen", SEEN_GAMES), ("Unseen", UNSEEN_GAMES)]):
            y = y_top - index
            new = row[index+1]
            new_rate = 100 * new / n
            ax.text(-.078, y, label, transform=row_coords, ha="center", va="center")
            points = [(new_rate, BLUE, "D", "left")]
            games_difference = rate_difference = "—"
            if historical is not None:
                old = historical[index]
                old_rate = 100 * old / n
                ax.plot([old_rate, new_rate], [y, y], color="#b8c3d5", lw=3, zorder=2)
                points = [(old_rate, ORANGE, "o", "right" if old < new else "left"),
                          (new_rate, BLUE, "D", "left" if old < new else "right")]
                games_difference = f"{new-old:+d} 局"
                rate_difference = f"{100*(new-old)/n:+.2f}"
            for rate, color, marker, align in points:
                ax.plot(rate, y, marker=marker, ms=9, color=color, zorder=3)
                ax.annotate(f"{rate:.2f}%", (rate, y), ha=align, va="center",
                            xytext=(-11 if align == "right" else 11, 0),
                            textcoords="offset points", fontsize=12, weight="bold",
                            bbox=dict(facecolor="white", edgecolor="none", pad=1))
            for position, value in [(1.115, games_difference), (1.345, rate_difference)]:
                ax.text(position, y, value, transform=row_coords, va="center",
                        ha="center", fontsize=12, weight="bold",
                        color=INK if historical is not None else MUTED)
    handles = [plt.Line2D([], [], color=color, marker=marker, linestyle="none",
                          markersize=9, label=label) for color, marker, label in
               [(ORANGE, "o", "历史 GRPO"), (BLUE, "D", "本次 GiGPO")]]
    ax.legend(handles=handles, loc="center", bbox_to_anchor=(.5, 1.05),
              ncols=2, frameon=False, handletextpad=.25, columnspacing=1.2)
    footer(fig, "差值为本次 GiGPO 减去历史 GRPO，按成功局数计算后四舍五入。“—”表示原章节缺少该步的对照数据。")
    save(fig, "historical_grpo_by_split")


def plot_micro_coverage():
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=.055, right=.95, bottom=.32, top=.71, wspace=.16)
    heading(fig, "同一批轨迹，产生了多少微观优势信号？",
            "前 80 轮 · 640 个不同游戏 · 5,120 条轨迹 · 109,511 个环境交互步骤")
    specs = [
        (axes[0], "按步骤统计（分母：109,511）", REUSE["steps"], [
            ("有相同 observation 的其他步骤", REUSE["matched_steps"], TEAL),
            ("分组包含来自不同轨迹的步骤", REUSE["cross_trajectory_steps"], PURPLE),
            ("微观优势非零", REUSE["nonzero_micro_steps"], BLUE),
        ]),
        (axes[1], "按轨迹统计（分母：5,120）", REUSE["trajectories"], [
            ("至少一步微观优势非零", REUSE["trajectories_with_nonzero_micro"], BLUE),
            ("排除首步后仍有微观信号", REUSE["trajectories_with_noninitial_micro"], TEAL),
        ]),
    ]
    for ax, title, denom, bars in specs:
        ax.set_title(title, loc="left", fontsize=12)
        ax.set(xlim=(0, 100), ylim=(-.25, 3), xticks=[0, 25, 50, 75, 100], yticks=[])
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=GRID)
        for idx, (label, count, color) in enumerate(bars):
            y = 2.45 - idx
            rate = 100 * count / denom
            ax.barh(y, 100, height=.32, color=LIGHT)
            ax.barh(y, rate, height=.32, color=color)
            ax.text(0, y+.28, f"{label} · {count:,}", fontsize=10.5, va="bottom")
            ax.text(rate-2, y, f"{rate:.2f}%", ha="right", va="center", color="white",
                    fontsize=10, weight="bold")
    fig.text(.055, .19,
             "149 / 5,120 条轨迹（2.91%）：宏观优势为零，加入微观项后获得训练信号。",
             fontsize=12, color=BLUE, bbox={"facecolor": LIGHT, "edgecolor": "none", "pad": 12})
    footer(fig, "统计使用 1e-12 零值阈值；步骤指标可能重叠，不能相加。\n"
                "没有额外 rollout；覆盖率衡量已有数据中的训练信号，不能换算为节省数据的比例。")
    save(fig, "micro_advantage_coverage")


def plot_tasks():
    fig, ax = plt.subplots(figsize=(12, 7.2))
    fig.subplots_adjust(left=.24, right=.96, bottom=.16, top=.78)
    heading(fig, "Unseen 六类任务：Step 40 与 Step 80",
            "固定的 134 个游戏；柱长表示成功率，标签同时保留成功局数与分母")
    y = np.arange(len(TASKS))
    for offset, column, color, label in [(-.18, 3, BLUE, "Step 40"), (.18, 4, ORANGE, "Step 80")]:
        rates = [100 * row[column] / row[2] for row in TASKS]
        bars = ax.barh(y+offset, rates, height=.30, color=color, label=label)
        ax.bar_label(bars, labels=[f"{row[column]}/{row[2]}  ·  {rate:.2f}%"
                                  for row, rate in zip(TASKS, rates)], padding=5, fontsize=10)
    ax.set(yticks=y, yticklabels=[row[0] for row in TASKS], xlim=(0, 128),
           xticks=[0, 25, 50, 75, 100], xlabel="成功率（%）")
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID)
    ax.legend(loc="lower right", frameon=False, ncols=2, bbox_to_anchor=(1, 1.02))
    footer(fig, "每类仅 17–31 个游戏。两次 checkpoint 的结果配对，但不代表独立训练重复实验。")
    save(fig, "unseen_task_results")


def plot_failures():
    fig, ax = plt.subplots(figsize=(12, 5.6))
    fig.subplots_adjust(left=.11, right=.96, bottom=.30, top=.75)
    heading(fig, "失败轨迹最终停在了哪里？",
            "只统计失败游戏；trajectory_too_long 表示上下文预算不足，而非运行耗时太长")
    failures = [TOTAL_GAMES-row[1]-row[2] for row in EVALUATION]
    context = [row[5] for row in EVALUATION]
    other = [a-b for a, b in zip(failures, context)]
    y = np.arange(4)
    ax.barh(y, context, height=.48, color=BLUE, label="上下文预算耗尽")
    ax.barh(y, other, left=context, height=.48, color=ORANGE, label="环境结束但未成功")
    for idx, (total, count) in enumerate(zip(failures, context)):
        ax.text(count/2, idx, f"{count} 局 · 占失败的 {100*count/total:.2f}%",
                color="white", ha="center", va="center", fontsize=11)
        ax.text(total+2, idx, f"共 {total} 局失败", va="center", fontsize=10.5)
    ax.set(yticks=y, yticklabels=[f"Step {row[0]}" for row in EVALUATION],
           xlim=(0, 151), xticks=[0, 25, 50, 75, 100, 125], xlabel="失败游戏数")
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID)
    fig.legend(loc="lower center", bbox_to_anchor=(.5, .115), ncols=2, frameon=False)
    footer(fig, "每个 checkpoint 另有 2 局以 environment_done 结束。终止方式不等于失败根因，放宽预算不保证成功。")
    save(fig, "failure_termination")


def plot_training_flow():
    fig = plt.figure(figsize=(13.2, 5.8))
    heading(fig, "一次 GiGPO 更新：在同一批轨迹上计算两层优势",
            "8 个游戏 × 每游戏 8 条轨迹；游戏组之间分别计算，不混合状态")
    ax = fig.add_axes([.035, .16, .93, .63])
    ax.set(xlim=(0, 13.2), ylim=(0, 4))
    ax.axis("off")

    def box(x, y, width, height, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), width, height,
                     boxstyle="round,pad=0.04,rounding_size=0.12", linewidth=1.2,
                     facecolor=LIGHT, edgecolor=color))
        ax.text(x+width/2, y+height*.76, title, ha="center", va="center",
                fontsize=12, weight="bold", color=color)
        ax.text(x+width/2, y+height*.34, body, ha="center", va="center",
                fontsize=11, linespacing=1.5)

    def arrow(start, end, color=MUTED):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>",
                     mutation_scale=15, lw=1.5, color=color,
                     connectionstyle="arc3", shrinkA=6, shrinkB=6))

    box(.1, 1.2, 3, 1.6, "采样并计算奖励",
        "64 条完整交互轨迹\n成功奖励\n− 对定义外的非法动作施加的惩罚", BLUE)
    box(3.75, 2.4, 3.8, 1.2, "宏观优势", "同游戏内比较整条轨迹奖励", TEAL)
    box(3.75, .1, 3.8, 1.8, "微观优势",
        "匹配 observation\n当前轨迹从匹配点起的折扣回报\n− 同组所有匹配点之后的折扣回报均值", PURPLE)
    box(8.25, 1.2, 2.45, 1.6, "合成步骤优势",
        r"宏观 $+\;\omega\;\times$ 微观" "\n仅赋给 assistant tokens", BLUE)
    box(11.35, 1.2, 1.7, 1.6, "更新参数", "PPO backward\noptimizer step", BLUE)
    arrow((3.1, 2), (3.75, 3), TEAL)
    arrow((3.1, 2), (3.75, 1), PURPLE)
    arrow((7.55, 3), (8.25, 2), TEAL)
    arrow((7.55, 1), (8.25, 2), PURPLE)
    arrow((10.7, 2), (11.35, 2), BLUE)
    footer(fig, r"均值包含当前匹配点，以及同一游戏中本轨迹或其他轨迹的所有相同观察。微观优势权重 $\omega$ 在本实验中取 1.0。")
    save(fig, "training_flow")


if __name__ == "__main__":
    configure()
    plot_training_flow()
    plot_checkpoints()
    plot_historical_comparison()
    plot_split_comparison()
    plot_micro_coverage()
    plot_tasks()
    plot_failures()
