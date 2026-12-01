"""Production pipeline: extract Japanese text labels from the figures in PDFs or page images.

  envs/venv-paddle/bin/python -I scripts/extract_figures.py data/own_docs/spec.pdf --out results/extract/spec
  envs/venv-paddle/bin/python -I scripts/extract_figures.py data/own_docs/ --out results/extract/all --dpi 200

Steps: PDF page -> PNG (PyMuPDF) -> PP-DocLayoutV3 figure detection -> crop + 2x upscale ->
       PP-OCRv6 (det + Japanese rec) on each crop -> labels with boxes in page coordinates.
Optionally also OCR the body text (--page-text).

Output: <out>/<doc>.json  {doc, pages:[{page, size, figures:[{bbox, layout_label, score, labels:[{text, box, conf}]}], text?}]}
        <out>/<doc>_figXX.png crops (with --save-crops) for checking.
For the highest accuracy on hard figures, a VLM re-read of the saved crops can be run with
scripts/runners/vlm_vllm.py (see README).
"""
import argparse, json, os, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(ROOT / "models" / "paddlex"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

FIG_LABELS = {"image", "figure", "chart"}


def pages_of(path: Path, dpi: int):
    if path.suffix.lower() == ".pdf":
        import fitz  # PyMuPDF
        with fitz.open(path) as doc:
            for i, pg in enumerate(doc):
                pix = pg.get_pixmap(dpi=dpi)
                yield i + 1, Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    else:
        yield 1, Image.open(path).convert("RGB")


def main(a):
    from paddleocr import LayoutDetection, PaddleOCR
    layout = LayoutDetection(model_name="PP-DocLayoutV3", device=a.device)
    ocr = PaddleOCR(lang="japan", ocr_version="PP-OCRv6", use_doc_orientation_classify=False,
                    use_doc_unwarping=False, use_textline_orientation=True, device=a.device)
    src = Path(a.input)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}) \
        if src.is_dir() else [src]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        t0, result = time.time(), {"doc": f.name, "pages": []}
        for pno, page in pages_of(f, a.dpi):
            arr = np.array(page)[:, :, ::-1]
            boxes = list(layout.predict(arr, batch_size=1, layout_nms=True))[0]["boxes"]
            figs = []
            for k, b in enumerate(x for x in boxes if x["label"] in FIG_LABELS and x["score"] >= a.min_score):
                x0, y0, x1, y1 = (int(v) for v in b["coordinate"])
                x0, y0 = max(0, x0 - a.pad), max(0, y0 - a.pad)
                x1, y1 = min(page.width, x1 + a.pad), min(page.height, y1 + a.pad)
                crop = page.crop((x0, y0, x1, y1))
                s = min(a.upscale, a.max_side / max(crop.size))
                if s > 1:
                    crop = crop.resize((round(crop.width * s), round(crop.height * s)), Image.LANCZOS)
                else:
                    s = 1.0
                r = list(ocr.predict(np.array(crop)[:, :, ::-1]))[0]
                labels = []
                for text, poly, conf in zip(r["rec_texts"], r["rec_polys"], r["rec_scores"]):
                    if not text.strip() or conf < a.min_conf:
                        continue
                    poly = np.asarray(poly, dtype=float) / s + [x0, y0]  # back to page coordinates
                    labels.append({"text": text, "conf": round(float(conf), 3),
                                   "box": [round(float(v)) for v in (*poly.min(0), *poly.max(0))]})
                if a.save_crops:
                    crop.save(out / f"{f.stem}_p{pno:03d}_fig{k:02d}.png")
                figs.append({"bbox": [x0, y0, x1, y1], "layout_label": b["label"], "score": round(float(b["score"]), 3),
                             "labels": labels})
            entry = {"page": pno, "size": [page.width, page.height], "figures": figs}
            if a.page_text:
                r = list(ocr.predict(arr))[0]
                entry["text"] = "\n".join(r["rec_texts"])
            result["pages"].append(entry)
            print(f"{f.name} p{pno}: {len(figs)} figure(s), {sum(len(x['labels']) for x in figs)} label(s)")
        (out / f"{f.stem}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"-> {out / (f.stem + '.json')}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="PDF, image, or a directory of them")
    ap.add_argument("--out", default=str(ROOT / "results" / "extract"))
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--device", default="gpu:0")
    ap.add_argument("--min-score", type=float, default=0.4, help="layout confidence for a figure")
    ap.add_argument("--min-conf", type=float, default=0.5, help="OCR confidence for a label")
    ap.add_argument("--pad", type=int, default=12)
    ap.add_argument("--upscale", type=float, default=2.0)
    ap.add_argument("--max-side", type=int, default=2400)
    ap.add_argument("--page-text", action="store_true", help="also OCR the whole page body text")
    ap.add_argument("--save-crops", action="store_true")
    main(ap.parse_args())
