#!/usr/bin/env bash
# 从仓库根目录运行：uv run --project local bash experiments/medical-opd/local/run_torch.sh sft
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
stage="${1:-medical}"
if (( $# > 0 )); then shift; fi
common=(--loss-reduction sum --microbatch-size 1 --swanlab-mode online)
case "$stage" in
  sft)
    python experiments/medical-opd/local/train_sft_torch.py \
      --num-epochs 3 --batch-size 16 --max-length 2048 \
      --output-dir outputs/medical-sft-torch "${common[@]}" "$@" ;;
  medical)
    python experiments/medical-opd/local/train_torch.py --stage medical --mode async \
      --teacher-model-path "${SFT_ADAPTER:?请设置 SFT_ADAPTER 为医疗 SFT adapter 目录}" \
      --teacher-device "${TEACHER_DEVICE:-cuda:1}" \
      --steps 300 --batch-size 4 --group-size 4 --sample-size 0 \
      --max-tokens 2048 --learning-rate 4e-5 --save-every-steps 300 \
      --output-dir outputs/medical-opd-torch "${common[@]}" "$@" ;;
  ceval)
    python experiments/medical-opd/local/train_torch.py --stage ceval \
      --student-state-path "${STUDENT_STATE:?请设置 STUDENT_STATE 为 Medical OPD checkpoint 目录}" \
      --steps 300 --batch-size 4 --group-size 4 --sample-size 0 \
      --max-tokens 2048 --learning-rate 5e-6 --save-every-steps 50 \
      --output-dir outputs/medical-ceval-torch "${common[@]}" "$@" ;;
  multi)
    python experiments/medical-opd/local/train_torch.py --stage multi \
      --medical-teacher-model-path "${SFT_ADAPTER:?请设置 SFT_ADAPTER 为医疗 SFT adapter 目录}" \
      --teacher-device "${TEACHER_DEVICE:-cuda:1}" \
      --steps 600 --medical-steps-per-cycle 1 --ceval-steps-per-cycle 1 \
      --batch-size 4 --group-size 4 --max-tokens 2048 \
      --learning-rate 1e-5 --save-every-steps 50 \
      --output-dir outputs/medical-multi-torch "${common[@]}" "$@" ;;
  *) printf '%s\n' '用法：uv run --project local bash experiments/medical-opd/local/run_torch.sh {sft|medical|ceval|multi} [参数]' >&2; exit 2 ;;
esac
