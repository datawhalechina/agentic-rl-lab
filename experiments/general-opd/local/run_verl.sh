#!/usr/bin/env bash
# 从仓库根目录运行：uv run --project local bash experiments/general-opd/local/run_verl.sh
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
nproc="${NPROC_PER_NODE:-1}"
[[ "$nproc" =~ ^[1-9][0-9]*$ ]] || { echo 'NPROC_PER_NODE must be a positive integer' >&2; exit 2; }
teacher_args=(--teacher-device "${TEACHER_DEVICE:-cuda:1}")
if (( nproc > 1 )); then
  devices="${TEACHER_DEVICES:-}"
  expect_devices=0
  for arg in "$@"; do
    if (( expect_devices )); then devices="$arg"; expect_devices=0; continue; fi
    case "$arg" in
      --teacher-devices) expect_devices=1 ;;
      --teacher-devices=*) devices="${arg#*=}" ;;
    esac
  done
  (( expect_devices == 0 )) || { echo '--teacher-devices requires a value' >&2; exit 2; }
  [[ -n "$devices" && "$devices" != ,* && "$devices" != *, && "$devices" != *,,* ]] || { echo 'Provide a nonempty teacher device for each local process' >&2; exit 2; }
  IFS=',' read -r -a device_list <<< "$devices"
  (( ${#device_list[@]} == nproc )) || { echo 'Teacher device count must equal NPROC_PER_NODE' >&2; exit 2; }
  for device in "${device_list[@]}"; do
    [[ "$device" =~ [^[:space:]] ]] || { echo 'Teacher devices must be nonempty' >&2; exit 2; }
  done
  teacher_args=(--teacher-devices "$devices")
fi
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-1}" \
  experiments/general-opd/local/train_verl.py \
  --mode sync --steps 10 --batch-size 4 --group-size 4 \
  --max-tokens 512 --sample-size 100 "${teacher_args[@]}" \
  --microbatch-size 1 --loss-reduction sum \
  --swanlab-mode online --output-dir outputs/general-opd-verl "$@"
