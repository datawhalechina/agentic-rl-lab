#!/usr/bin/env bash
# 从仓库根目录运行：uv run --project local bash experiments/grpo/local/run_torch.sh
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
python -m experiments.grpo.local.train_torch \
  --base-model "${MODEL_DIR:?请设置模型目录}" \
  --output-dir outputs/grpo-torch "$@"
