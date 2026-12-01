# Japanese OCR benchmark: building-material documents and figure labels

All numbers are percentages; higher is better. **1 − CER** uses CER capped at 1 per item. **char F1** is order-free character overlap. **label recall** is the share of figure labels reproduced verbatim after normalisation: NFKC, markup stripped, whitespace removed.

## Key findings (run 2026-12-01, RTX 5080 16 GB)

**For figure labels in building-material documents, which is the goal:**

1. **Most document-OCR models skip the text inside figures** when given a whole page. GLM-OCR (34%), PaddleOCR-VL (14%), olmOCR-2 (4%), dots.ocr (2%) and NDLOCR-Lite (7%) read the body text well (char F1 ≈ 97%) but drop most figure callouts. dots.ocr v1 does this by design: its layout schema leaves out the text of "Picture" regions under every prompt.
2. **Layout → crop → OCR fixes it.** PP-DocLayoutV3 found the figure on 100% of pages (0.16 s/page). OCR on the 2× upscaled crop raises label recall to 90–97% for most models: GLM-OCR 34 → 90%, MinerU2.5 47 → 95%, olmOCR-2 4 → 95%.
3. **Best accuracy: Qwen3-VL-8B-Instruct (FP8).** It reaches 97.2% figure-label recall on crops and 96.1% even on full pages, is the best overall on the full-page tiers (92.2), and handles 縦書き well (96.6%). The costs are about 9 GB of FP8 weights on a 16 GB GPU and about 4.3 s per A4 page.
4. **Best balance: Qwen3.5-OCR-JP-2B** (a Japanese specialist) with layout crops: 96.9% at about 0.5 s per image, and 96–97% on both vertical and horizontal pages. Its HTML/mermaid output needs tag stripping, which the evaluator already does.
5. **Fastest: PP-OCRv6 + layout crops.** It gets 92% figure-label recall at 0.15 s/image with a tiny model, gives a **bounding box and confidence for every label**, and also runs on CPU. It is weakest on small text (78% recall when labels are 13–18 px). It reads multi-column and vertical pages in line-detection order, so its page CER is poor even though its characters are right (char F1 98%).
6. **MinerU2.5-Pro (1.2B)** is a strong small alternative: 95.4% on crops and 95.4% on bare figures.

**Text in general:**
- **Vertical text (縦書き)** splits the models. NDLOCR-Lite (99.4%), dots.ocr (97.4%), Qwen3-VL (96.6%) and Qwen3.5-OCR-JP (96.3%) handle it. DeepSeek-OCR-2 collapses (9.3%, repetition loops), and olmOCR-2 (56%), MinerU (69%) and GLM-OCR (71%) lose the column order.
- **NDLOCR-Lite** (CPU only) is the best choice for clean book-style pages (99.2%) and old NDL print lines (71% exact). It misses figure labels.
- **Chinese/Japanese character mix-ups** (约/約, 则/則, 现/現, 图/図) appear in GLM-OCR and PaddleOCR-VL output on old prints and captions. Check for them if you deploy those models.
- **DeepSeek-OCR-2** ranks last for Japanese: it fails on vertical text and tiny line crops, while scoring 96% on horizontal pages.

## Recommendation
**Production pipeline:** PDF → 200 dpi pages → PP-DocLayoutV3 figure detection → crop with 2× upscale → OCR the crop.
- Default: **PP-OCRv6** on the crop (`scripts/extract_figures.py`). It is fast and gives label boxes for highlighting or linking.
- When accuracy matters more than speed, re-read the crops with **Qwen3.5-OCR-JP-2B** (light) or **Qwen3-VL-8B FP8** (best). Both are Apache-2.0.
- Validate on 20–50 real building-material pages (`data/own_docs/`) before choosing. The figure tiers here are synthetic, so they approximate catalogue drawings but don't replace real ones.

## Caveats
- `figlabels` and `figdocs` are generated, using clean CAD-like drawings and Noto fonts. Real scans, hand-drawn sketches, rotated callouts and photos with overlays will be harder.
- Line tier: honmono stores vertical NDL lines rotated 90°. These were rotated back to upright vertical lines for every model, and roughly 5% of them were originally horizontal headings. NDLOCR-Lite got a white margin around line crops (its detector expects page context). PP-OCRv6 got its pipeline's standard rotation for tall crops.
- Qwen3-VL-8B ran the figure tiers with `max_num_seqs=8` and `gpu_memory_utilization=0.88` after an out-of-memory error at higher concurrency. Accuracy is unaffected, and its s/img reflects the lower batch size.
- Speeds are wall-clock on one RTX 5080. vLLM models are batched and Paddle/NDL are sequential, so compare speeds within an engine family.


## Overall ranking

| # | Model | Size | Licence | Easy lines | Medium pages | Hard | Figure labels | Doc page → figure labels (full page) | (layout crop) | Overall | s/img |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Qwen3-VL-8B-Instruct (FP8) | 8B | Apache-2.0 | 76.5 | 98.2 | 92.5 | 98.0 | 96.1 | 97.2 | **92.2** | 1.54 |
| 2 | Qwen3.5-OCR-JP-2B | 2B | Apache-2.0 | 71.4 | 96.7 | 91.3 | 94.8 | 74.9 | 96.9 | **85.8** | 0.52 |
| 3 | MinerU2.5-Pro-2605 | 1.2B | Apache-2.0 | 72.5 | 84.3 | 90.0 | 95.4 | 47.1 | 95.4 | **77.9** | 0.27 |
| 4 | PaddleOCR PP-OCRv6 medium | ~0.1B | Apache-2.0 | 73.2 | 24.3 | 95.1 | 94.3 | 85.2 | 92.0 | **74.4** | 0.15 |
| 5 | GLM-OCR | 0.9B | MIT | 66.6 | 84.7 | 90.3 | 89.5 | 33.8 | 89.7 | **73.0** | 0.60 |
| 6 | PaddleOCR-VL-1.6 | 0.9B | Apache-2.0 | 70.1 | 94.4 | 86.4 | 64.5 | 13.6 | 58.2 | **65.8** | 0.24 |
| 7 | olmOCR-2-7B (FP8) | 7B | Apache-2.0 | 43.8 | 77.0 | 88.7 | 94.8 | 3.6 | 95.0 | **61.6** | 0.91 |
| 8 | NDLOCR-Lite v2 (NDL) | tiny/CPU | CC BY 4.0 (layout backbone: DINOv3 licence) | 78.8 | 99.2 | 87.8 | 33.3 | 6.7 | 39.4 | **61.2** | 0.37 |
| 9 | dots.ocr | 1.7B | MIT | 61.9 | 97.4 | 87.8 | 3.8 | 2.4 | 7.6 | **50.6** | 0.94 |
| 10 | DeepSeek-OCR-2 | 3B | Apache-2.0 | 18.3 | 52.7 | 58.9 | 78.7 | 27.7 | 74.9 | **47.3** | 0.44 |

Overall is the mean of the five full-page tier metrics. s/img is the mean wall time per image across tiers. vLLM models run batched on the RTX 5080, Paddle runs sequentially on the GPU, and NDLOCR-Lite runs on the CPU.

Layout model (PP-DocLayoutV3) found the embedded figure on **100%** of figdocs pages (IoU ≥ 0.5) at 0.164 s/page.

## Per-tier detail

### easy: real cropped text lines (honmono: NDL print + ICDAR scene), 300

| Model | mode | n | 1−CER | char P | char R | char F1 | line acc | label recall | empty out |
|---|---|---|---|---|---|---|---|---|---|
| NDLOCR-Lite v2 (NDL) | page | 300 | 78.8 | 80.6 | 81.0 | 80.5 | 71.3 | – | 0.7 |
| Qwen3-VL-8B-Instruct (FP8) | page | 300 | 76.5 | 79.5 | 77.1 | 78.1 | 58.0 | – | 0.0 |
| PaddleOCR PP-OCRv6 medium | page | 300 | 73.2 | 78.8 | 73.8 | 75.7 | 50.0 | – | 1.3 |
| MinerU2.5-Pro-2605 | page | 300 | 72.5 | 76.5 | 72.9 | 74.4 | 53.0 | – | 0.0 |
| Qwen3.5-OCR-JP-2B | page | 300 | 71.4 | 75.2 | 72.0 | 73.1 | 55.0 | – | 6.0 |
| PaddleOCR-VL-1.6 | page | 300 | 70.1 | 74.6 | 70.9 | 72.4 | 47.3 | – | 0.3 |
| GLM-OCR | page | 300 | 66.6 | 71.8 | 68.2 | 69.6 | 39.7 | – | 0.0 |
| dots.ocr | page | 300 | 61.9 | 66.0 | 65.1 | 64.9 | 41.0 | – | 16.7 |
| olmOCR-2-7B (FP8) | page | 300 | 43.8 | 46.9 | 45.9 | 45.6 | 21.7 | – | 0.0 |
| DeepSeek-OCR-2 | page | 300 | 18.3 | 21.4 | 19.4 | 20.1 | 3.7 | – | 0.0 |

### medium: synthetic full pages, 1-4 columns, half vertical 縦書き (JSSODa), 150

| Model | mode | n | 1−CER | char P | char R | char F1 | line acc | label recall | empty out |
|---|---|---|---|---|---|---|---|---|---|
| NDLOCR-Lite v2 (NDL) | page | 150 | 99.2 | 99.8 | 99.2 | 99.5 | – | – | 0.0 |
| Qwen3-VL-8B-Instruct (FP8) | page | 150 | 98.2 | 99.0 | 98.9 | 98.8 | – | – | 0.0 |
| dots.ocr | page | 150 | 97.4 | 98.6 | 98.5 | 98.4 | – | – | 0.0 |
| Qwen3.5-OCR-JP-2B | page | 150 | 96.7 | 99.2 | 98.9 | 98.8 | – | – | 0.0 |
| PaddleOCR-VL-1.6 | page | 150 | 94.4 | 99.6 | 96.8 | 98.0 | – | – | 0.0 |
| GLM-OCR | page | 150 | 84.7 | 92.9 | 90.4 | 90.2 | – | – | 0.0 |
| MinerU2.5-Pro-2605 | page | 150 | 84.3 | 97.8 | 98.4 | 97.9 | – | – | 0.0 |
| olmOCR-2-7B (FP8) | page | 150 | 77.0 | 84.6 | 92.5 | 85.4 | – | – | 0.0 |
| DeepSeek-OCR-2 | page | 150 | 52.7 | 68.0 | 68.5 | 64.5 | – | – | 0.0 |
| PaddleOCR PP-OCRv6 medium | page | 150 | 24.3 | 99.3 | 96.8 | 98.0 | – | – | 0.0 |

### hard: noisy multi-column pages with embedded images (Synth-JDoc, 120) + real signboard photos (JaWildText, 100)

| Model | mode | n | 1−CER | char P | char R | char F1 | line acc | label recall | empty out |
|---|---|---|---|---|---|---|---|---|---|
| PaddleOCR PP-OCRv6 medium | page | 220 | 29.2 | 97.1 | 93.7 | 95.1 | – | 65.7 | 0.0 |
| Qwen3-VL-8B-Instruct (FP8) | page | 220 | 68.5 | 94.3 | 94.0 | 92.5 | – | 76.6 | 0.0 |
| Qwen3.5-OCR-JP-2B | page | 220 | 72.3 | 94.5 | 91.2 | 91.3 | – | 67.8 | 0.0 |
| GLM-OCR | page | 220 | 69.3 | 95.6 | 87.0 | 90.3 | – | 65.3 | 0.0 |
| MinerU2.5-Pro-2605 | page | 220 | 69.3 | 96.2 | 87.5 | 90.0 | – | 60.3 | 0.0 |
| olmOCR-2-7B (FP8) | page | 220 | 66.1 | 96.0 | 86.5 | 88.7 | – | 60.6 | 0.0 |
| NDLOCR-Lite v2 (NDL) | page | 220 | 67.4 | 95.9 | 85.5 | 87.8 | – | 52.8 | 0.0 |
| dots.ocr | page | 220 | 71.1 | 94.1 | 86.1 | 87.8 | – | 57.3 | 0.9 |
| PaddleOCR-VL-1.6 | page | 220 | 65.5 | 92.0 | 83.7 | 86.4 | – | 50.2 | 0.0 |
| DeepSeek-OCR-2 | page | 220 | 37.2 | 66.7 | 60.8 | 58.9 | – | 31.2 | 0.0 |

### figlabels: synthetic building-material drawings with callout labels, 300

| Model | mode | n | 1−CER | char P | char R | char F1 | line acc | label recall | empty out |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-8B-Instruct (FP8) | page | 300 | 28.3 | 99.7 | 99.7 | 99.7 | – | 98.0 | 0.0 |
| MinerU2.5-Pro-2605 | page | 300 | 28.9 | 99.5 | 98.8 | 99.1 | – | 95.4 | 0.0 |
| Qwen3.5-OCR-JP-2B | page | 300 | 14.7 | 62.9 | 97.3 | 70.2 | – | 94.8 | 0.0 |
| olmOCR-2-7B (FP8) | page | 300 | 29.2 | 99.4 | 98.7 | 99.0 | – | 94.8 | 0.0 |
| PaddleOCR PP-OCRv6 medium | page | 300 | 27.2 | 98.8 | 98.8 | 98.8 | – | 94.3 | 0.0 |
| GLM-OCR | page | 300 | 27.7 | 98.5 | 98.0 | 98.2 | – | 89.5 | 0.0 |
| DeepSeek-OCR-2 | page | 300 | 27.1 | 94.2 | 90.6 | 91.9 | – | 78.7 | 0.0 |
| PaddleOCR-VL-1.6 | page | 300 | 25.0 | 91.4 | 88.3 | 89.6 | – | 64.5 | 0.0 |
| NDLOCR-Lite v2 (NDL) | page | 300 | 21.3 | 85.7 | 43.2 | 53.4 | – | 33.3 | 0.0 |
| dots.ocr | page | 300 | 3.6 | 25.0 | 4.1 | 6.6 | – | 3.8 | 75.0 |

### figdocs: A4 document pages with an embedded, down-scaled building figure, 100 (target use case)

| Model | mode | n | 1−CER | char P | char R | char F1 | line acc | label recall | empty out |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-8B-Instruct (FP8) | page | 100 | 95.5 | 99.9 | 99.8 | 99.8 | – | 96.1 | 0.0 |
| PaddleOCR PP-OCRv6 medium | page | 100 | 95.7 | 99.5 | 99.1 | 99.3 | – | 85.2 | 0.0 |
| Qwen3.5-OCR-JP-2B | page | 100 | 71.8 | 77.8 | 92.3 | 83.1 | – | 74.9 | 0.0 |
| MinerU2.5-Pro-2605 | page | 100 | 93.8 | 99.7 | 96.1 | 97.5 | – | 47.1 | 0.0 |
| GLM-OCR | page | 100 | 94.9 | 99.7 | 96.5 | 98.1 | – | 33.8 | 0.0 |
| DeepSeek-OCR-2 | page | 100 | 86.9 | 91.9 | 90.5 | 90.8 | – | 27.7 | 0.0 |
| PaddleOCR-VL-1.6 | page | 100 | 94.2 | 99.7 | 95.1 | 97.2 | – | 13.6 | 0.0 |
| NDLOCR-Lite v2 (NDL) | page | 100 | 94.7 | 99.9 | 94.9 | 97.3 | – | 6.7 | 0.0 |
| olmOCR-2-7B (FP8) | page | 100 | 94.7 | 99.9 | 94.9 | 97.3 | – | 3.6 | 0.0 |
| dots.ocr | page | 100 | 94.5 | 99.9 | 94.6 | 97.2 | – | 2.4 | 0.0 |
| Qwen3-VL-8B-Instruct (FP8) | crop | 100 | 2.8 | 99.7 | 5.4 | 10.1 | – | 97.2 | 0.0 |
| Qwen3.5-OCR-JP-2B | crop | 100 | 2.8 | 73.8 | 5.5 | 9.8 | – | 96.9 | 0.0 |
| MinerU2.5-Pro-2605 | crop | 100 | 2.9 | 99.5 | 5.3 | 10.0 | – | 95.4 | 0.0 |
| olmOCR-2-7B (FP8) | crop | 100 | 2.9 | 99.4 | 5.3 | 10.0 | – | 95.0 | 0.0 |
| PaddleOCR PP-OCRv6 medium | crop | 100 | 2.9 | 98.7 | 5.3 | 10.0 | – | 92.0 | 0.0 |
| GLM-OCR | crop | 100 | 2.9 | 99.0 | 5.3 | 10.0 | – | 89.7 | 0.0 |
| DeepSeek-OCR-2 | crop | 100 | 2.7 | 95.6 | 5.0 | 9.4 | – | 74.9 | 0.0 |
| PaddleOCR-VL-1.6 | crop | 100 | 2.5 | 89.9 | 4.7 | 8.9 | – | 58.2 | 0.0 |
| NDLOCR-Lite v2 (NDL) | crop | 100 | 1.8 | 90.6 | 2.6 | 5.0 | – | 39.4 | 0.0 |
| dots.ocr | crop | 100 | 0.4 | 37.0 | 0.4 | 0.8 | – | 7.6 | 63.0 |

## Vertical (縦書き) vs horizontal, medium tier, 1 − CER

| name                       |   horizontal |   vertical |
|:---------------------------|-------------:|-----------:|
| DeepSeek-OCR-2             |         96.2 |        9.3 |
| GLM-OCR                    |         98.2 |       71.2 |
| MinerU2.5-Pro-2605         |         99.8 |       68.7 |
| NDLOCR-Lite v2 (NDL)       |         99   |       99.4 |
| PaddleOCR PP-OCRv6 medium  |         37.4 |       11.2 |
| PaddleOCR-VL-1.6           |         99.2 |       89.5 |
| Qwen3-VL-8B-Instruct (FP8) |         99.7 |       96.6 |
| Qwen3.5-OCR-JP-2B          |         97.2 |       96.3 |
| dots.ocr                   |         97.5 |       97.4 |
| olmOCR-2-7B (FP8)          |         97.6 |       56.3 |

## Hard tier by source, char F1

| name                       |   JaWildText/board |   Synth-JDoc |
|:---------------------------|-------------------:|-------------:|
| DeepSeek-OCR-2             |               55.7 |         61.6 |
| GLM-OCR                    |               88.8 |         91.5 |
| MinerU2.5-Pro-2605         |               81.2 |         97.4 |
| NDLOCR-Lite v2 (NDL)       |               75   |         98.5 |
| PaddleOCR PP-OCRv6 medium  |               91.8 |         97.8 |
| PaddleOCR-VL-1.6           |               77.3 |         94   |
| Qwen3-VL-8B-Instruct (FP8) |               88.8 |         95.5 |
| Qwen3.5-OCR-JP-2B          |               82.4 |         98.8 |
| dots.ocr                   |               76.1 |         97.5 |
| olmOCR-2-7B (FP8)          |               78.9 |         96.9 |

## figdocs label recall split by `small_text`

|                                        |   False |   True |
|:---------------------------------------|--------:|-------:|
| ('DeepSeek-OCR-2', 'crop')             |    77.6 |   67.8 |
| ('DeepSeek-OCR-2', 'page')             |    35.5 |    7.8 |
| ('GLM-OCR', 'crop')                    |    93.2 |   80.5 |
| ('GLM-OCR', 'page')                    |    44   |    7.6 |
| ('MinerU2.5-Pro-2605', 'crop')         |    96.6 |   92.3 |
| ('MinerU2.5-Pro-2605', 'page')         |    57.6 |   20   |
| ('NDLOCR-Lite v2 (NDL)', 'crop')       |    45.2 |   24.7 |
| ('NDLOCR-Lite v2 (NDL)', 'page')       |     8   |    3.5 |
| ('PaddleOCR PP-OCRv6 medium', 'crop')  |    97.3 |   78.2 |
| ('PaddleOCR PP-OCRv6 medium', 'page')  |    90.2 |   72.3 |
| ('PaddleOCR-VL-1.6', 'crop')           |    62.9 |   46.4 |
| ('PaddleOCR-VL-1.6', 'page')           |    18.4 |    1.1 |
| ('Qwen3-VL-8B-Instruct (FP8)', 'crop') |    97.8 |   95.6 |
| ('Qwen3-VL-8B-Instruct (FP8)', 'page') |    96.9 |   94.1 |
| ('Qwen3.5-OCR-JP-2B', 'crop')          |    98.2 |   93.3 |
| ('Qwen3.5-OCR-JP-2B', 'page')          |    73.5 |   78.4 |
| ('dots.ocr', 'crop')                   |     9.7 |    2.4 |
| ('dots.ocr', 'page')                   |     2.3 |    2.6 |
| ('olmOCR-2-7B (FP8)', 'crop')          |    96.1 |   92.1 |
| ('olmOCR-2-7B (FP8)', 'page')          |     4.7 |    1   |

## figdocs label recall split by `degraded`

|                                        |   False |   True |
|:---------------------------------------|--------:|-------:|
| ('DeepSeek-OCR-2', 'crop')             |    76.8 |   73.5 |
| ('DeepSeek-OCR-2', 'page')             |    36.2 |   21.6 |
| ('GLM-OCR', 'crop')                    |    92.3 |   87.8 |
| ('GLM-OCR', 'page')                    |    38.8 |   30.2 |
| ('MinerU2.5-Pro-2605', 'crop')         |    96.3 |   94.7 |
| ('MinerU2.5-Pro-2605', 'page')         |    57.5 |   39.5 |
| ('NDLOCR-Lite v2 (NDL)', 'crop')       |    42.5 |   37.2 |
| ('NDLOCR-Lite v2 (NDL)', 'page')       |     7.6 |    6.1 |
| ('PaddleOCR PP-OCRv6 medium', 'crop')  |    95.2 |   89.6 |
| ('PaddleOCR PP-OCRv6 medium', 'page')  |    87.3 |   83.7 |
| ('PaddleOCR-VL-1.6', 'crop')           |    57.1 |   59.1 |
| ('PaddleOCR-VL-1.6', 'page')           |    14.8 |   12.6 |
| ('Qwen3-VL-8B-Instruct (FP8)', 'crop') |    98.7 |   96.1 |
| ('Qwen3-VL-8B-Instruct (FP8)', 'page') |    96.1 |   96.1 |
| ('Qwen3.5-OCR-JP-2B', 'crop')          |    96.2 |   97.3 |
| ('Qwen3.5-OCR-JP-2B', 'page')          |    67.5 |   80.2 |
| ('dots.ocr', 'crop')                   |    11.7 |    4.7 |
| ('dots.ocr', 'page')                   |     2.9 |    1.9 |
| ('olmOCR-2-7B (FP8)', 'crop')          |    93.7 |   95.9 |
| ('olmOCR-2-7B (FP8)', 'page')          |     3.9 |    3.5 |

## figdocs label recall split by `fig_scale<0.7`

|                                        |   False |   True |
|:---------------------------------------|--------:|-------:|
| ('DeepSeek-OCR-2', 'crop')             |    74.9 |   74.9 |
| ('DeepSeek-OCR-2', 'page')             |    35.9 |   18.9 |
| ('GLM-OCR', 'crop')                    |    91.3 |   87.9 |
| ('GLM-OCR', 'page')                    |    49.4 |   17   |
| ('MinerU2.5-Pro-2605', 'crop')         |    95.4 |   95.4 |
| ('MinerU2.5-Pro-2605', 'page')         |    59.6 |   33.6 |
| ('NDLOCR-Lite v2 (NDL)', 'crop')       |    39.7 |   39.2 |
| ('NDLOCR-Lite v2 (NDL)', 'page')       |    10.8 |    2.3 |
| ('PaddleOCR PP-OCRv6 medium', 'crop')  |    93.2 |   90.6 |
| ('PaddleOCR PP-OCRv6 medium', 'page')  |    87.1 |   83.2 |
| ('PaddleOCR-VL-1.6', 'crop')           |    57.5 |   59.1 |
| ('PaddleOCR-VL-1.6', 'page')           |    20.6 |    5.9 |
| ('Qwen3-VL-8B-Instruct (FP8)', 'crop') |    97.6 |   96.6 |
| ('Qwen3-VL-8B-Instruct (FP8)', 'page') |    97   |   95.2 |
| ('Qwen3.5-OCR-JP-2B', 'crop')          |    96.9 |   96.8 |
| ('Qwen3.5-OCR-JP-2B', 'page')          |    83.8 |   65.2 |
| ('dots.ocr', 'crop')                   |     6.4 |    9   |
| ('dots.ocr', 'page')                   |     2.7 |    2   |
| ('olmOCR-2-7B (FP8)', 'crop')          |    95.9 |   94   |
| ('olmOCR-2-7B (FP8)', 'page')          |     6.3 |    0.8 |

## Accuracy vs speed

![accuracy vs speed](accuracy_vs_speed.png)
