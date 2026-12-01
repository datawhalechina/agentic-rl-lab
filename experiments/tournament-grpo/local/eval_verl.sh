#!/usr/bin/env bash
# 从仓库根目录运行：uv run --project local bash experiments/tournament-grpo/local/eval_verl.sh '<actor checkpoint 或 adapter 目录>' generate
# 第一个参数是原生 actor checkpoint 或已导出的 adapter 目录。
set -euo pipefail
chapter_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export TUTORIAL_ROOT="$(cd -- "${chapter_dir}/../../.." && pwd)"
export PYTHONPATH="${TUTORIAL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
checkpoint="${1:?请提供 actor checkpoint 或 adapter 目录}"
shift
if [[ -f "${checkpoint}/adapter_config.json" ]]; then
  weights="${checkpoint}"
elif [[ -f "${checkpoint}/adapter/adapter_config.json" ]]; then
  weights="${checkpoint}/adapter"
else
  weights="${checkpoint}/export"
  if [[ ! -f "${weights}/lora_adapter/adapter_config.json" ]]; then
    python -m verl.model_merger merge --backend fsdp --local_dir "${checkpoint}" --target_dir "${weights}"
  fi
  if [[ -f "${weights}/lora_adapter/adapter_config.json" ]]; then
    weights="${weights}/lora_adapter"
  fi
fi
weights="$(python -m local.verl_export "${weights}")"
exec python "${chapter_dir}/eval_torch.py" --model-path "${weights}" "$@"
