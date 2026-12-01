#!/usr/bin/env bash
# 从仓库根目录运行：uv run --project local bash experiments/spec-o3/local/run_sft_verl.sh
set -euo pipefail
chapter_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export TUTORIAL_ROOT="$(cd -- "${chapter_dir}/../../.." && pwd)"
export PYTHONPATH="${TUTORIAL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export VERL_USE_EXTERNAL_PLUGINS=none
cd -- "${TUTORIAL_ROOT}"
exec torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-1}" \
  "${chapter_dir}/train_sft_verl.py" "$@"
