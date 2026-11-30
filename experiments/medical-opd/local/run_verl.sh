#!/usr/bin/env bash
# 从仓库根目录运行：uv run --project local bash experiments/medical-opd/local/run_verl.sh sft
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
stage="${1:-medical}"
if (( $# > 0 )); then shift; fi
launcher=(torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-1}")
common=(--loss-reduction sum --microbatch-size 1 --swanlab-mode online)
if [[ "$stage" == medical || "$stage" == multi ]]; then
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
fi
case "$stage" in
  sft)
    "${launcher[@]}" experiments/medical-opd/local/train_sft_verl.py \
      --num-epochs 3 --batch-size 16 --max-length 2048 \
      --output-dir outputs/medical-sft-verl "${common[@]}" "$@" ;;
  medical)
    "${launcher[@]}" experiments/medical-opd/local/train_verl.py --stage medical --mode async \
      --teacher-model-path "${SFT_ADAPTER:?请设置 SFT_ADAPTER 为医疗 SFT adapter 目录}" \
      "${teacher_args[@]}" \
      --steps 300 --batch-size 4 --group-size 4 --sample-size 0 \
      --max-tokens 2048 --learning-rate 4e-5 --save-every-steps 300 \
      --output-dir outputs/medical-opd-verl "${common[@]}" "$@" ;;
  ceval)
    "${launcher[@]}" experiments/medical-opd/local/train_verl.py --stage ceval \
      --student-state-path "${STUDENT_STATE:?请设置 STUDENT_STATE 为 Medical OPD checkpoint 目录}" \
      --steps 300 --batch-size 4 --group-size 4 --sample-size 0 \
      --max-tokens 2048 --learning-rate 5e-6 --save-every-steps 50 \
      --output-dir outputs/medical-ceval-verl "${common[@]}" "$@" ;;
  multi)
    "${launcher[@]}" experiments/medical-opd/local/train_verl.py --stage multi \
      --medical-teacher-model-path "${SFT_ADAPTER:?请设置 SFT_ADAPTER 为医疗 SFT adapter 目录}" \
      "${teacher_args[@]}" \
      --steps 600 --medical-steps-per-cycle 1 --ceval-steps-per-cycle 1 \
      --batch-size 4 --group-size 4 --max-tokens 2048 \
      --learning-rate 1e-5 --save-every-steps 50 \
      --output-dir outputs/medical-multi-verl "${common[@]}" "$@" ;;
  *) printf '%s\n' '用法：uv run --project local bash experiments/medical-opd/local/run_verl.sh {sft|medical|ceval|multi} [参数]' >&2; exit 2 ;;
esac
