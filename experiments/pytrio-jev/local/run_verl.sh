#!/usr/bin/env bash
# 从仓库根目录先获取共用项目的 Python，再运行：
# export JEV_PYTHON="$(uv run --project local python -c 'import sys; print(sys.executable)')"
# uv run --project local bash experiments/pytrio-jev/local/run_verl.sh
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
if [[ "${NPROC_PER_NODE:-1}" != "1" ]]; then
  echo "JEV verl 训练必须严格使用单 rank 单 GPU" >&2
  exit 2
fi
if [[ -z "${JEV_PYTHON:-}" || ! -x "${JEV_PYTHON}" ]]; then
  echo "JEV verl 训练必须使用冻结运行时的 JEV_PYTHON" >&2
  exit 2
fi
export PYTHON_EXEC="${JEV_PYTHON}"
"${JEV_PYTHON}" -B -u -m torch.distributed.run --standalone --nproc_per_node=1 \
  experiments/pytrio-jev/local/train_verl.py \
  --epochs 2 --batch-size 16 --save-every 60 \
  --loss-reduction sum --microbatch-size 1 \
  --swanlab-mode online --output-dir outputs/pytrio-jev-verl "$@"
