#!/usr/bin/env bash
# 使用 verl 内置的同步训练器运行 DAPO，默认读取 verl_native.yaml。
# 从仓库根目录运行：
# uv run --project local bash experiments/dapo/local/train_ppo.sh trainer.total_training_steps=10
set -euo pipefail

chapter_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export TUTORIAL_ROOT="$(cd -- "${chapter_dir}/../../.." && pwd)"
export PYTHONPATH="${TUTORIAL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export VERL_USE_EXTERNAL_MODULES=experiments.dapo.local.verl_registry
export VERL_USE_EXTERNAL_PLUGINS=none
export SWANLAB_MODE="${SWANLAB_MODE:-online}"
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-${TUTORIAL_ROOT}/outputs/dapo-verl-native/swanlog}"

cd -- "${TUTORIAL_ROOT}"
exec python -m verl.trainer.main_ppo \
  --config-dir "${chapter_dir}" --config-name "${CONFIG_NAME:-verl_native}" \
  "$@"
