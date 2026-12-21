# Score Centering Quick Start

Run all commands from the repository root, using the Python environment locked by the repository. You only need to log in to PyTRIO and SwanLab when sampling, training, evaluating, or uploading logs; replotting figures from existing records can be done offline.

## Environment and data

```shell
uv sync --frozen
uv run --frozen trio login
uv run --frozen swanlab login
```

On the first run, the scripts automatically load `openai/gsm8k` with its `main` configuration. The first round uses seed 42 and a fixed test subset of 64 questions. Raw training JSON files are saved in `outputs/` in this chapter.

## First-round short training: what is the minimum to run?

The minimal experiment runs three groups: SC alone (`sc`), CISPO + SC (`tis-sc`), and CISPO (`tis`). Each group samples for 20 rounds and then automatically runs greedy evaluation on the same 64 questions. According to the PyTRIO bill for this run, training for the three groups cost ¥10.02 and the three final evaluations cost ¥0.18, for a total of ¥10.20. The first command is an optional offline gradient test.

```shell
uv run --frozen python experiments/score-centering/test_loss.py
uv run --frozen python experiments/score-centering/train.py --method sc
uv run --frozen python experiments/score-centering/train.py --method tis-sc
uv run --frozen python experiments/score-centering/train.py --method tis
uv run --frozen python experiments/score-centering/analysis.py --reference experiments/score-centering/outputs/gsm8k-tis-s42.json experiments/score-centering/outputs/gsm8k-sc-s42.json experiments/score-centering/outputs/gsm8k-tis-sc-s42.json
```

To reproduce the full first-round comparison in the main text, add one Base evaluation and two short training runs for IS and PPO. Evaluating Base alone cost ¥0.09; PPO reuses PyTRIO's built-in clipped objective and cost ¥1.17 for training and ¥0.08 for final evaluation.

```shell
uv run --frozen python experiments/score-centering/eval.py --name gsm8k-base-s42
uv run --frozen python experiments/score-centering/train.py --method naive-is
uv run --frozen python experiments/score-centering/train.py --method ppo
uv run --frozen python experiments/score-centering/analysis.py
```

The training entry point automatically saves checkpoints and evaluates on the fixed set. To keep records from multiple trial runs, specify a new experiment name with `--name` and pass the corresponding result file paths to `analysis.py`. To run evaluation from saved training records, use the command below.

```shell
uv run --frozen python experiments/score-centering/eval.py --record experiments/score-centering/outputs/gsm8k-sc-s42.json
```

## Calibration and second-round stress setting

Here the "stress setting" means delaying sampler synchronization. The model producing answers keeps using old weights, and the learning model only syncs what it has learned to the sampler every 16 actual updates. This lets us observe how probability ratios, validation curves, and final correct-answer counts change as the two sides pull apart.

Calibration reads back four sampling checkpoints from the first round: IS, CISPO, SC, and CISPO + SC. To reproduce from scratch, complete these four training runs in your own account first. The calibration script then picks a refresh interval using independent trajectories; this experiment selected 16. All three stress groups use training seed 31415. You can skip the first command if you already have complete calibration results.

```shell
uv run --frozen python experiments/score-centering/staleness_calibration.py
uv run --frozen python experiments/score-centering/staleness_trial.py --method tis --condition pressure --seed 31415
uv run --frozen python experiments/score-centering/staleness_trial.py --method tis-sc --condition pressure --seed 31415
uv run --frozen python experiments/score-centering/staleness_trial.py --method sc --condition pressure --seed 31415
```

## Offline recomputation and replotting

After completing the five first-round groups, calibration, and the three stress runs, the three commands below read the records in this chapter's `outputs/`, double-check per-question scores, summarize validation curves, and generate the four metric figures in the main text. When existing records are stored in another directory, pass that records directory to the plotting command with `--outputs <记录目录>`. To view only this experiment's step-by-step metrics, open the [public SwanLab records](https://swanlab.cn/@lujunlin-cn/agentic-rl-lab-score-centering/v1/zl9p4a/runs) directly.

```shell
uv run --frozen python experiments/score-centering/analysis.py
uv run --frozen python experiments/score-centering/staleness_summary.py
uv run --frozen python experiments/score-centering/plot_results.py
```

The four metric figures are written to this chapter's `images/` directory.
