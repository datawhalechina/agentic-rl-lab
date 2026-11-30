#!/usr/bin/env bash
# 从仓库根目录运行：uv run --project local bash experiments/pytrio-jev/local/run_torch.sh
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
python experiments/pytrio-jev/local/train_torch.py \
  --epochs 2 --batch-size 16 --save-every 60 \
  --loss-reduction sum --microbatch-size 1 \
  --swanlab-mode online --output-dir outputs/pytrio-jev-torch "$@"
