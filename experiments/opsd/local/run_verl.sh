#!/usr/bin/env bash
# 从仓库根目录运行：uv run --project local bash experiments/opsd/local/run_verl.sh
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
mode=async
forward=()
while (( $# )); do
  case "$1" in
    --mode)
      (( $# >= 2 )) || { printf '%s\n' '--mode 缺少 sync 或 async' >&2; exit 2; }
      mode="$2"; shift 2 ;;
    --mode=*) mode="${1#*=}"; shift ;;
    *) forward+=("$1"); shift ;;
  esac
done
mode_args=(--mode "$mode")
case "$mode" in
  async) mode_args+=(--max-concurrency 32) ;;
  sync) ;;
  *) printf 'mode 必须是 sync 或 async：%s\n' "$mode" >&2; exit 2 ;;
esac
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-1}" \
  experiments/opsd/local/train_verl.py \
  "${mode_args[@]}" --steps 100 --batch-size 32 --group-size 1 \
  --max-tokens 1024 --sample-size 0 --save-every-steps 25 \
  --loss-reduction sum --microbatch-size 1 \
  --swanlab-mode online --output-dir outputs/opsd-verl ${forward[@]+"${forward[@]}"}
