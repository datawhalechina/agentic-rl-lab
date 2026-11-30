#!/usr/bin/env bash
# 从仓库根目录运行：uv run --project local bash experiments/tournament-grpo/local/train_ppo.sh
# CONFIG_NAME 默认读本章主配置（verl.yaml）；CONFIG_NAME=verl_native 读与 verl 自带算法对照的配置。
set -euo pipefail
chapter_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export TUTORIAL_ROOT="$(cd -- "${chapter_dir}/../../.." && pwd)"
export PYTHONPATH="${TUTORIAL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export VERL_USE_EXTERNAL_MODULES=experiments.tournament-grpo.local.verl_registry
export VERL_USE_EXTERNAL_PLUGINS=none
export SWANLAB_MODE="${SWANLAB_MODE:-online}"
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-${TUTORIAL_ROOT}/outputs/tournament-grpo-verl/swanlog}"
cd -- "${TUTORIAL_ROOT}"
exec python -m verl.trainer.main_ppo \
  --config-dir "${chapter_dir}" --config-name "${CONFIG_NAME:-verl}" \
  "$@"
