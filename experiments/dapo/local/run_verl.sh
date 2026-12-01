#!/usr/bin/env bash
# 从仓库根目录运行：uv run --project local bash experiments/dapo/local/run_verl.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
exec torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-1}" \
  experiments/dapo/local/train_verl.py "$@"
