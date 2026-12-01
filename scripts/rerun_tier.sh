#!/usr/bin/env bash
# Re-run one tier (page mode) for the given models (default: all 10), then re-evaluate + report.
#   scripts/rerun_tier.sh easy [model ...]
set -u
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_PROGRESS_BARS=1
tier=$1; shift
MODELS=${@:-ndlocr_lite ppocrv6 glm_ocr paddleocr_vl mineru25 dots_ocr qwen35_ocr_jp deepseek_ocr2 olmocr2 qwen3vl8b}
for m in $MODELS; do
  case $m in
    ndlocr_lite) py="envs/venv-ndl/bin/python -I scripts/runners/ndl.py" ;;
    ppocrv6)     py="envs/venv-paddle/bin/python -I scripts/runners/ppocr.py" ;;
    *)           py="envs/venv-vllm/bin/python -I scripts/runners/vlm_vllm.py --model $m" ;;
  esac
  rm -rf "outputs/$m/$tier/page"
  $py --tier "$tier" --mode page >> "results/rerun_${tier}_$m.log" 2>&1
  echo "$(date +%H:%M) rerun $tier $m rc=$?" | tee -a results/run_all.status
done
envs/venv-hf/bin/python -I scripts/evaluate.py > results/evaluate.log 2>&1
envs/venv-hf/bin/python -I scripts/report.py
