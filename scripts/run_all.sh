#!/usr/bin/env bash
# Full benchmark: every model x every tier (full-page mode) + figdocs crop mode, then evaluate + report.
#   scripts/run_all.sh                 # all models
#   scripts/run_all.sh glm_ocr ppocrv6 # subset
# Logs: results/run_<model>.log   Outputs: outputs/<model>/<tier>/<mode>/
set -u
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_PROGRESS_BARS=1
TIERS=${TIERS:-easy,medium,hard,figlabels,figdocs}
VLMS="glm_ocr paddleocr_vl mineru25 dots_ocr qwen35_ocr_jp deepseek_ocr2 olmocr2 qwen3vl8b"
MODELS=${@:-ndlocr_lite ppocrv6 $VLMS}

# figure crops for the 'crop' mode (layout model = PP-DocLayoutV3)
[ -f data/figdocs/crops.jsonl ] || envs/venv-paddle/bin/python -I scripts/layout_crop.py --tier figdocs > results/layout_figdocs.log 2>&1

for m in $MODELS; do
  log=results/run_$m.log; : > "$log"
  start=$(date +%s)
  case $m in
    ndlocr_lite) py="envs/venv-ndl/bin/python -I scripts/runners/ndl.py" ;;
    ppocrv6)     py="envs/venv-paddle/bin/python -I scripts/runners/ppocr.py" ;;
    *)           py="envs/venv-vllm/bin/python -I scripts/runners/vlm_vllm.py --model $m" ;;
  esac
  $py --tier "$TIERS" --mode page >> "$log" 2>&1;  rc1=$?
  $py --tier figdocs  --mode crop >> "$log" 2>&1;  rc2=$?
  echo "$(date +%H:%M) $m page_rc=$rc1 crop_rc=$rc2 took=$(( $(date +%s) - start ))s" | tee -a results/run_all.status
done

envs/venv-hf/bin/python -I scripts/evaluate.py > results/evaluate.log 2>&1
envs/venv-hf/bin/python -I scripts/report.py
