# japanese-figure-ocr-bench

**A benchmark of 10 open-source OCR models, from lightweight to heavy, for extracting Japanese text from documents, especially the labels inside figures in building-material documents** (callouts such as 石膏ボード t=12.5, 透湿防水シート, 鉄筋 D13@200).

It includes 5 test tiers from easy to hard, a reproducible environment for each engine, a scoring script, and a production **PDF → figure-label extractor**.

![accuracy vs speed](results/accuracy_vs_speed.png)

## TL;DR

- Given a whole page, **most OCR models skip the text inside figures**. GLM-OCR found 34% of figure labels, PaddleOCR-VL 14%, olmOCR-2 4% and dots.ocr 2%.
- **Layout detection → crop → OCR fixes it.** PP-DocLayoutV3 found the figure on 100% of pages, and OCR on the cropped figure reaches **90–97% label recall** with most models.
- **Best accuracy:** [Qwen3-VL-8B-Instruct-FP8](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-FP8), with 97.2% label recall on crops and 96.1% even on full pages.
- **Best balance:** [Qwen3.5-OCR-JP-2B](https://huggingface.co/ebinan92/Qwen3.5-ocr-jp-2b), with 96.9% on crops at about 0.5 s per image.
- **Fastest:** [PP-OCRv6](https://github.com/PaddlePaddle/PaddleOCR) on crops, with 92% at 0.15 s per image. It returns a bounding box per label and runs on CPU too. It is the default in `scripts/extract_figures.py`.

Full report: [`results/report.md`](results/report.md) · Conclusions: [`results/findings.md`](results/findings.md) · Licences: [`results/licenses.md`](results/licenses.md)

---

## Comparison table

All numbers are percentages; higher is better. Hardware: one RTX 5080 (16 GB).

| # | Model | Size | Licence | Easy lines<br>1−CER | Medium pages<br>1−CER | Hard<br>char F1 | Figure labels<br>recall | Doc page → figure labels<br>**full page** | Doc page → figure labels<br>**layout crop** | Overall | s/img |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Qwen3-VL-8B-Instruct (FP8) | 8B | Apache-2.0 | 76.5 | 98.2 | 92.5 | **98.0** | **96.1** | **97.2** | **92.2** | 1.54 |
| 2 | Qwen3.5-OCR-JP-2B | 2B | Apache-2.0 | 71.4 | 96.7 | 91.3 | 94.8 | 74.9 | 96.9 | 85.8 | 0.52 |
| 3 | MinerU2.5-Pro-2605 | 1.2B | Apache-2.0 | 72.5 | 84.3 | 90.0 | 95.4 | 47.1 | 95.4 | 77.9 | 0.27 |
| 4 | PaddleOCR PP-OCRv6 (medium) | ~0.1B | Apache-2.0 | 73.2 | 24.3* | **95.1** | 94.3 | 85.2 | 92.0 | 74.4 | **0.15** |
| 5 | GLM-OCR | 0.9B | MIT | 66.6 | 84.7 | 90.3 | 89.5 | 33.8 | 89.7 | 73.0 | 0.60 |
| 6 | PaddleOCR-VL-1.6 | 0.9B | Apache-2.0 | 70.1 | 94.4 | 86.4 | 64.5 | 13.6 | 58.2 | 65.8 | 0.24 |
| 7 | olmOCR-2-7B (FP8) | 7B | Apache-2.0 | 43.8 | 77.0 | 88.7 | 94.8 | 3.6 | 95.0 | 61.6 | 0.91 |
| 8 | NDLOCR-Lite v2 | tiny (CPU) | CC BY 4.0 | **78.8** | **99.2** | 87.8 | 33.3 | 6.7 | 39.4 | 61.2 | 0.37 |
| 9 | dots.ocr | 1.7B | MIT | 61.9 | 97.4 | 87.8 | 3.8 | 2.4 | 7.6 | 50.6 | 0.94 |
| 10 | DeepSeek-OCR-2 | 3B | Apache-2.0 | 18.3 | 52.7 | 58.9 | 78.7 | 27.7 | 74.9 | 47.3 | 0.44 |

*PP-OCRv6 reads multi-column and vertical pages in line-detection order. Its characters are right (char F1 98.0) but the order is wrong, which inflates CER.
Overall is the mean of the five full-page tier metrics. s/img is wall-clock time: batched for vLLM models, sequential for Paddle and NDL.

**Vertical writing (縦書き), medium tier, 1 − CER:**
NDLOCR-Lite 99.4 · dots.ocr 97.4 · Qwen3-VL-8B 96.6 · Qwen3.5-OCR-JP 96.3 · PaddleOCR-VL 89.5 · GLM-OCR 71.2 · MinerU2.5 68.7 · olmOCR-2 56.3 · DeepSeek-OCR-2 9.3

**Why the crop matters.** On the same document page, GLM-OCR missed the two vertical labels (胴縁, 鋼製束) on the full page and got all 6 on the crop:

| full page (GLM-OCR) | layout crop (GLM-OCR) |
|---|---|
| アスファルトルーフィング / 大引 / 金属サイディング / 軽量鉄骨下地 t=50 | アスファルトルーフィング / 大引 / 金属サイディング / **胴縁** / **鋼製束** / 軽量鉄骨下地 t=50 |

---

## Models

| # | Model | Link | Params | Licence | Engine used |
|---|---|---|---|---|---|
| 1 | NDLOCR-Lite v2 (National Diet Library) | [github.com/ndl-lab/ndlocr-lite](https://github.com/ndl-lab/ndlocr-lite) | tiny | CC BY 4.0 (layout backbone distilled from DINOv3) | ONNX, CPU |
| 2 | PP-OCRv6 medium det + rec (`lang=japan`) | [github.com/PaddlePaddle/PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) | ~0.1B | Apache-2.0 | PaddleOCR 3.7 |
| 3 | GLM-OCR | [zai-org/GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) | 0.9B | MIT | vLLM |
| 4 | PaddleOCR-VL-1.6 | [PaddlePaddle/PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) | 0.9B | Apache-2.0 | vLLM |
| 5 | MinerU2.5-Pro-2605 | [opendatalab/MinerU2.5-Pro-2605-1.2B](https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B) | 1.2B | Apache-2.0 | vLLM + mineru-vl-utils |
| 6 | dots.ocr | [dots-studio/dots.ocr](https://huggingface.co/dots-studio/dots.ocr) | 1.7B | MIT | vLLM |
| 7 | Qwen3.5-OCR-JP-2B | [ebinan92/Qwen3.5-ocr-jp-2b](https://huggingface.co/ebinan92/Qwen3.5-ocr-jp-2b) | 2B | Apache-2.0 | vLLM |
| 8 | DeepSeek-OCR-2 | [deepseek-ai/DeepSeek-OCR-2](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2) | 3B | Apache-2.0 | vLLM |
| 9 | olmOCR-2-7B-1025 (FP8) | [allenai/olmOCR-2-7B-1025-FP8](https://huggingface.co/allenai/olmOCR-2-7B-1025-FP8) | 7B | Apache-2.0 | vLLM |
| 10 | Qwen3-VL-8B-Instruct (FP8) | [Qwen/Qwen3-VL-8B-Instruct-FP8](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-FP8) | 8B | Apache-2.0 | vLLM |
| – | PP-DocLayoutV3 (figure detection for crop mode) | [PaddlePaddle/PP-DocLayoutV3](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3) | – | Apache-2.0 | PaddleOCR 3.7 |

Excluded because their licences are not open source: Chandra OCR 2 (modified OpenRAIL-M with a revenue cap) and YomiToku (CC BY-NC-SA).

---

## Datasets (easy → hard)

Images are **not** stored in this repo. `scripts/download_datasets.py` and the generators rebuild them deterministically. Below are 2–3 samples per tier, downscaled; the full-size files are in [`docs/samples/`](docs/samples), with ground truth in `samples.json`.

### 1. Easy: real cropped text lines (300)
Source: **[eridgd/honmono-ocr-test](https://huggingface.co/datasets/eridgd/honmono-ocr-test)** (CC BY 4.0): NDL modern and pre-war print plus ICDAR-MLT Japanese scene text. NDL lines are stored rotated by honmono, so they were restored to upright vertical form. Metric: 1 − CER and exact line accuracy.

| NDL print (vertical) | NDL pre-war print (vertical) | ICDAR scene text |
|---|---|---|
| <img src="docs/samples/easy/honmono_901168_R0000014_contents_L_0002.png" height="160"> | <img src="docs/samples/easy/honmono_834826_R0000188_0055.png" height="160"> | <img src="docs/samples/easy/honmono_mlt19_synth_oxford_30_0_002.png" width="200"> |
| 第九章違約者處分 | 〔三〕豫後 | 柳川公園 |

### 2. Medium: synthetic full pages, 1–4 columns, 50% vertical (150)
Source: **[llm-jp/JSSODa](https://huggingface.co/datasets/llm-jp/JSSODa)**, validation split (CC BY 4.0). Metric: 1 − CER.

| vertical, multi-column | horizontal, multi-column |
|---|---|
| <img src="docs/samples/medium/jssoda_014015.jpg" width="320"> | <img src="docs/samples/medium/jssoda_019831.jpg" width="320"> |
| 手加減という言葉には、相手に対する思いやりや配慮が… | 戦国時代、多くの城が築かれたが、中には難攻不落と… |

### 3. Hard: noisy pages with embedded images + real signboard photos (220)
Sources: **[llm-jp/Synth-JDoc](https://huggingface.co/datasets/llm-jp/Synth-JDoc)** (CC BY 4.0; 120 noisy multi-column pages with figures and captions) and **[llm-jp/jawildtext](https://huggingface.co/datasets/llm-jp/jawildtext)** (Apache-2.0; 100 real dense-signboard photos from `board_vqa`, with polygon text). Metric: char F1, plus label recall for the photos.

| Synth-JDoc (vertical, scan noise) | JaWildText: spec board | JaWildText: historic-site board |
|---|---|---|
| <img src="docs/samples/hard/synthjdoc_000173.jpg" width="250"> | <img src="docs/samples/hard/jawild_0091.jpg" width="250"> | <img src="docs/samples/hard/jawild_0128.jpg" width="250"> |
| アクリル樹脂：現代社会における重要性と環境への配慮… | EF62形 / EF63形 / 諸元表 / 車軸配置 / 96.00t … (95 text regions) | 発掘された葛西城 / 葛西城址公園 / 水戸街道 … (65 text regions) |

### 4. Figure labels: synthetic building-material drawings (300)
Generated by **`scripts/make_figlabels.py`** (this repo). It draws wall, floor and roof sections and product sketches, with callout labels from about 70 construction-material terms combined with specs (t=12.5, @455, D13@200, JIS A 6901 …), dimension lines and captions. Labels vary in font (Noto Sans or Serif CJK, regular or bold), size (13–30 px) and direction (15% vertical), and 40% of drawings get scan-like blur and JPEG noise. Metric: **label recall**.

| wall section | wall section, vertical label | floor section |
|---|---|---|
| <img src="docs/samples/figlabels/figlabel_0000.jpg" width="250"> | <img src="docs/samples/figlabels/figlabel_0003.jpg" width="250"> | <img src="docs/samples/figlabels/figlabel_0012.jpg" width="250"> |
| 基礎 · フローリング 16K · 押出成形セメント板 16K · 柱 JIS A 6901 · モルタル · 120 · 図3 基礎断面図 | 鋼製束 FL+500 · 複層ガラス · バックアップ材 D10 · シーリング材 · 透湿防水シート 不燃材料 · 母屋 GL±0 · 間柱 不燃材料 · 2,400 | 水切り 準不燃材料 · 防蟻処理 · 窯業系サイディング · 笠木 · アンカーボルト · 捨てコンクリート 準不燃材料 · 303 |

### 5. Figdocs: document pages with an embedded figure (100). This is the target use case.
Generated by **`scripts/make_figdocs.py`**: an A4 page at 200 dpi with a title, Japanese body text (from JSSODa train, CC BY 4.0) and one building figure scaled to 49–98% of its size, so labels get small. Each model is run on the **full page** and on the **layout crop** (PP-DocLayoutV3 → 2× upscale). Metric: **figure-label recall**.

| page | page | layout crop of the first page |
|---|---|---|
| <img src="docs/samples/figdocs/figdoc_0000.jpg" width="230"> | <img src="docs/samples/figdocs/figdoc_0001.jpg" width="230"> | <img src="docs/samples/figdocs/figdoc_0000__fig0_crop.jpg" width="280"> |
| labels: 大引 · 鋼製束 · 軽量鉄骨下地 t=50 · 金属サイディング · アスファルトルーフィング · 胴縁 | labels: 透湿防水シート L=300 · ロックウール @303 · 胴縁 · 窯業系サイディング 910×1820 · 伸縮目地 · 笠木 · 鋼製束 · 図7 製品寸法図 | |

---

## Repository layout
```
scripts/
  setup_envs.sh          create the 4 uv venvs from requirements/
  download_datasets.py   easy / medium / hard tiers (samples + manifests)
  make_figlabels.py      synthetic building-figure generator
  make_figdocs.py        synthetic document pages with embedded figures
  layout_crop.py         PP-DocLayoutV3 figure detection -> crops (crop mode)
  runners/               ndl.py (NDLOCR-Lite), ppocr.py (PP-OCRv6), vlm_vllm.py (8 VLMs), common.py
  run_all.sh             every model x every tier + crop mode -> evaluate -> report
  rerun_tier.sh          re-run one tier for all models
  evaluate.py            CER, char P/R/F1, line accuracy, label recall (has --selftest)
  report.py              results/report.md + chart
  extract_figures.py     production pipeline: PDF -> figure labels JSON
requirements/            pinned package lists per venv (venv-vllm, venv-paddle, venv-ndl, venv-hf)
results/                 scores.csv, per_item.csv, overall.csv, report.md, findings.md, licenses.md, chart
docs/samples/            sample images shown above
data/own_docs/           put your own PDFs here (git-ignored)
```

## Setup
Requirements: Linux, an NVIDIA GPU with 16 GB or more (tested on an RTX 5080 with driver CUDA 13.2), [uv](https://github.com/astral-sh/uv), and about 70 GB of disk for weights, venvs and data.

```bash
git clone https://github.com/PrinceVerma04/japanese-figure-ocr-bench.git
cd japanese-figure-ocr-bench
scripts/setup_envs.sh                       # venv-hf, venv-ndl, venv-paddle, venv-vllm (Python 3.12)
sudo apt install fonts-noto-cjk             # Noto Sans/Serif CJK, used by the figure generators
```

| venv | contents |
|---|---|
| `envs/venv-vllm` | vLLM 0.30, torch 2.13 (cu132), transformers 5.24, mineru-vl-utils, olmocr: the 8 VLMs |
| `envs/venv-paddle` | paddlepaddle-gpu 3.4 (cu129), paddleocr 3.7: PP-OCRv6, PP-DocLayoutV3, extractor |
| `envs/venv-ndl` | NDLOCR-Lite (onnxruntime, CPU) |
| `envs/venv-hf` | data download, generators, evaluation, report |

Notes for Blackwell GPUs without a system CUDA toolkit: the runner sets `VLLM_USE_FLASHINFER_SAMPLER=0` and `VLLM_USE_DEEP_GEMM=0` (both JIT-compile with nvcc), and `TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1` for DeepSeek-OCR-2. The 7–8B models run in FP8 with an 8k context.

## Reproduce the benchmark
```bash
envs/venv-hf/bin/python -I scripts/download_datasets.py    # ~2 GB download
envs/venv-hf/bin/python -I scripts/make_figlabels.py 300
envs/venv-hf/bin/python -I scripts/make_figdocs.py 100
scripts/run_all.sh                                          # ~1.5 h on an RTX 5080; weights download on first use
# subset: scripts/run_all.sh glm_ocr ppocrv6
envs/venv-hf/bin/python -I scripts/evaluate.py --selftest   # metric sanity check
```

## Extract figure labels from your own PDFs
```bash
envs/venv-paddle/bin/python -I scripts/extract_figures.py data/own_docs/ --out results/extract --save-crops [--page-text]
```
The output is `results/extract/<doc>.json`:
```json
{"doc": "test_spec.pdf", "pages": [{"page": 1, "size": [2481, 3509], "figures": [{"bbox": [591, 880, 1889, 2169],
  "layout_label": "chart", "score": 0.678,
  "labels": [{"text": "繊維強化セメント板 FL+500", "conf": 0.967, "box": [640, 1426, 1011, 1467]}, "..."]}]}]}
```
For the highest accuracy, re-read the saved crops with a VLM: wrap them as a tier (`data/<name>/images` plus a `manifest.jsonl` with `kind: "figure"`), then run `envs/venv-vllm/bin/python -I scripts/runners/vlm_vllm.py --model qwen35_ocr_jp --tier <name>`.

## Caveats
- The figure tiers are synthetic, using clean CAD-like line art. Validate on real catalogue and spec PDFs before choosing a model.
- Speeds are single-GPU wall-clock times. Compare them within an engine family: vLLM runs are batched, Paddle and NDL are sequential.
- Every model used its documented OCR prompt. Prompt tuning could change rankings for general VLMs such as Qwen3-VL and olmOCR.

## Acknowledgements and licences
Code is MIT (see `LICENSE`). Sample images in `docs/samples/` come from honmono-ocr-test (CC BY 4.0, National Diet Library and ICDAR MLT), JSSODa and Synth-JDoc (CC BY 4.0, llm-jp), and JaWildText (Apache-2.0, llm-jp); the figure samples are generated by this repo. Model weights are not redistributed. Each model keeps its own licence (see [`results/licenses.md`](results/licenses.md)).
