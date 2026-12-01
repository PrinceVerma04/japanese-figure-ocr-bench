#!/usr/bin/env bash
# Smoke test: each vLLM model on 3 figure images. Logs -> results/smoke_<model>.log
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_PROGRESS_BARS=1
for m in ${@:-paddleocr_vl mineru25 dots_ocr qwen35_ocr_jp deepseek_ocr2 olmocr2 qwen3vl8b}; do
  envs/venv-vllm/bin/python -I scripts/runners/vlm_vllm.py --model $m --tier figlabels --limit 3 > results/smoke_$m.log 2>&1
  echo "$m EXIT $? $(grep -o '"sec_per_img": [0-9.]*' results/smoke_$m.log)"
done
