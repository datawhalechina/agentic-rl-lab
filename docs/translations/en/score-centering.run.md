# Score Centering quick start

Run all commands from the repository root using its locked Python environment. PyTRIO and SwanLab authentication is needed for cloud runs and tracking. Existing records can be plotted offline.

## Environment and data

```shell
uv sync --frozen
uv run --frozen trio login
uv run --frozen swanlab login
```

On first use the scripts load the `main` configuration of `openai/gsm8k`. The short runs use training seed 42 and a fixed test subset of 64 questions. Training JSON files are saved in the chapter’s `outputs/` directory.

## Which short runs make up the smallest comparison?

Run standalone SC (`sc`), CISPO + SC (`tis-sc`) and CISPO (`tis`). Each samples 20 rounds and finishes by greedily evaluating the same 64 questions. Our PyTRIO bill for these runs totaled ¥10.02 for training and ¥0.18 for the three evaluations, or ¥10.20 overall. The first command is an optional offline gradient check.

```shell
uv run --frozen python experiments/score-centering/test_loss.py
uv run --frozen python experiments/score-centering/train.py --method sc
uv run --frozen python experiments/score-centering/train.py --method tis-sc
uv run --frozen python experiments/score-centering/train.py --method tis
uv run --frozen python experiments/score-centering/analysis.py --reference experiments/score-centering/outputs/gsm8k-tis-s42.json experiments/score-centering/outputs/gsm8k-sc-s42.json experiments/score-centering/outputs/gsm8k-tis-sc-s42.json
```

For the full short comparison, add one Base evaluation and the IS and PPO runs. The Base evaluation cost ¥0.09. PPO used PyTRIO’s built-in clipped objective. Its training cost ¥1.17 and its final evaluation cost ¥0.08.

```shell
uv run --frozen python experiments/score-centering/eval.py --name gsm8k-base-s42
uv run --frozen python experiments/score-centering/train.py --method naive-is
uv run --frozen python experiments/score-centering/train.py --method ppo
uv run --frozen python experiments/score-centering/analysis.py
```

The training script saves its checkpoint and evaluates it on the fixed set. For repeated trials, pass a new `--name` and give the corresponding paths to `analysis.py`. To finish evaluation from a saved training record, run the following command.

```shell
uv run --frozen python experiments/score-centering/eval.py --record experiments/score-centering/outputs/gsm8k-sc-s42.json
```

## Calibration and the stress runs

Calibration reads the four short-run IS, CISPO, SC and CISPO + SC sampler checkpoints. For a fresh reproduction, train those four under your account first. The calibration script uses independent trajectories to select a refresh interval. It selected 16 in our experiment. All three stress runs use seed 31415. Skip the first command if you already have complete calibration results.

```shell
uv run --frozen python experiments/score-centering/staleness_calibration.py
uv run --frozen python experiments/score-centering/staleness_trial.py --method tis --condition pressure --seed 31415
uv run --frozen python experiments/score-centering/staleness_trial.py --method tis-sc --condition pressure --seed 31415
uv run --frozen python experiments/score-centering/staleness_trial.py --method sc --condition pressure --seed 31415
```

## Recompute and plot offline

After completing the five short runs, calibration and three stress runs, the commands below read the chapter’s `outputs/`, check per-question results, summarize validation and regenerate the four quantitative figures. If your records are elsewhere, pass `--outputs <directory>` to the plotting script. The logged metrics for our runs are also available on [SwanLab](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/v1/zl9p4a/runs).

```shell
uv run --frozen python experiments/score-centering/analysis.py
uv run --frozen python experiments/score-centering/staleness_summary.py
uv run --frozen python experiments/score-centering/plot_results.py
```

The four plots are written to the chapter’s `images/` directory.
