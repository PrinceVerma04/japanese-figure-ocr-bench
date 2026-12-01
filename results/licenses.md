# Licences (checked 2026-12-01 against each Hugging Face model card or repo LICENSE)

Policy: open-source only (OSI-approved licences, or CC-BY for weights). Re-check a model's licence before production use.

| # | Model | Repo | Weights licence | Notes |
|---|---|---|---|---|
| 1 | NDLOCR-Lite v2 | github.com/ndl-lab/ndlocr-lite | CC BY 4.0 | The layout model's backbone is distilled from DINOv3, so Meta's DINOv3 licence terms also apply to the bundled layout weights. Attribution to NDL is required. |
| 2 | PP-OCRv6 medium det/rec | PaddlePaddle (via paddleocr 3.7) | Apache-2.0 | |
| 3 | GLM-OCR | zai-org/GLM-OCR | MIT | |
| 4 | PaddleOCR-VL-1.6 | PaddlePaddle/PaddleOCR-VL-1.6 | Apache-2.0 | |
| 5 | MinerU2.5-Pro-2605-1.2B | opendatalab/MinerU2.5-Pro-2605-1.2B | Apache-2.0 | The older MinerU2.5-2509 is AGPL-3.0. Use the 2604/2605 Pro releases. |
| 6 | dots.ocr | dots-studio/dots.ocr | MIT | |
| 7 | Qwen3.5-OCR-JP-2B | ebinan92/Qwen3.5-ocr-jp-2b | Apache-2.0 | Community model. Its author says it was trained on independently built data. |
| 8 | DeepSeek-OCR-2 | deepseek-ai/DeepSeek-OCR-2 | Apache-2.0 | DeepSeek-OCR v1 is MIT. |
| 9 | olmOCR-2-7B-1025-FP8 | allenai/olmOCR-2-7B-1025-FP8 | Apache-2.0 | |
| 10 | Qwen3-VL-8B-Instruct-FP8 | Qwen/Qwen3-VL-8B-Instruct-FP8 | Apache-2.0 | |
| – | PP-DocLayoutV3 (layout/crop step) | PaddlePaddle/PP-DocLayoutV3 | Apache-2.0 | |

Excluded:
- **Chandra OCR 2** (datalab-to): its modified OpenRAIL-M licence is free only under $2M in revenue or funding and forbids competing with Datalab's API, so it isn't open source.
- **YomiToku**: CC BY-NC-SA 4.0 (non-commercial).

## Datasets
| Tier | Dataset | Licence |
|---|---|---|
| easy | eridgd/honmono-ocr-test | CC BY 4.0 (NDL + ICDAR MLT sources) |
| medium | llm-jp/JSSODa (validation) | CC BY 4.0 |
| hard | llm-jp/Synth-JDoc | CC BY 4.0 |
| hard | llm-jp/jawildtext (board_vqa) | Apache-2.0 |
| figlabels / figdocs | generated locally (scripts/make_figlabels.py, make_figdocs.py). figdocs body text comes from JSSODa train | own data + CC BY 4.0 |

Dropped from the plan:
- VJRODa: its GitLab LFS host returned HTTP 500, and its images must be rebuilt from about 74 external PDFs.
- TheFinAI/OCR_Task_JA: gated, non-commercial, and has no OCR ground truth.
- deepcopy/japanese-synthetic-ocr-150k: no licence stated.
