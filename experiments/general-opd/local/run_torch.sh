#!/usr/bin/env bash
# 从仓库根目录运行：uv run --project local bash experiments/general-opd/local/run_torch.sh
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
python experiments/general-opd/local/train_torch.py \
  --mode sync --steps 10 --batch-size 4 --group-size 4 \
  --max-tokens 512 --sample-size 100 --teacher-device "${TEACHER_DEVICE:-cuda:1}" \
  --microbatch-size 1 --loss-reduction sum \
  --swanlab-mode online --output-dir outputs/general-opd-torch "$@"
