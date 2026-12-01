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
