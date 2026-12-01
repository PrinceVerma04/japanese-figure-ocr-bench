"""Detect figure regions with PP-DocLayoutV3 and save upscaled crops for 'crop' mode.

  envs/venv-paddle/bin/python -I scripts/layout_crop.py --tier figdocs [--device gpu:0]

Writes data/<tier>/crops/*.png and data/<tier>/crops.jsonl {crop_id, page_id, image, label, score, bbox}.
If the manifest has fig_bbox, also reports detection recall (IoU >= 0.5) -> results/layout_<tier>.json
"""
import argparse, json, os, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(ROOT / "models" / "paddlex"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
from PIL import Image  # noqa: E402

FIG_LABELS = {"image", "figure", "chart", "header_image", "footer_image", "seal"}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def main(a):
    from paddleocr import LayoutDetection
    model = LayoutDetection(model_name="PP-DocLayoutV3", device=a.device)
    man = [json.loads(l) for l in open(ROOT / "data" / a.tier / "manifest.jsonl", encoding="utf-8")]
    crop_dir = ROOT / "data" / a.tier / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    rows, hits, labels_seen, t0 = [], 0, {}, time.time()
    for r in man:
        page = Image.open(ROOT / r["image"]).convert("RGB")
        res = list(model.predict(str(ROOT / r["image"]), batch_size=1, layout_nms=True))[0]
        boxes = res["boxes"]
        for b in boxes:
            labels_seen[b["label"]] = labels_seen.get(b["label"], 0) + 1
        figs = [b for b in boxes if b["label"] in FIG_LABELS and b["score"] >= a.min_score]
        if r.get("fig_bbox") and any(iou(b["coordinate"], r["fig_bbox"]) >= 0.5 for b in figs):
            hits += 1
        for k, b in enumerate(figs):
            x0, y0, x1, y1 = (int(v) for v in b["coordinate"])
            x0, y0 = max(0, x0 - a.pad), max(0, y0 - a.pad)
            x1, y1 = min(page.width, x1 + a.pad), min(page.height, y1 + a.pad)
            crop = page.crop((x0, y0, x1, y1))
            s = min(a.upscale, a.max_side / max(crop.size))
            if s > 1:
                crop = crop.resize((round(crop.width * s), round(crop.height * s)), Image.LANCZOS)
            cid = f"{r['id']}__fig{k}"
            dst = crop_dir / f"{cid}.png"
            crop.save(dst)
            rows.append(dict(crop_id=cid, page_id=r["id"], image=str(dst.relative_to(ROOT)), label=b["label"],
                             score=round(float(b["score"]), 3), bbox=[x0, y0, x1, y1]))
    with open(ROOT / "data" / a.tier / "crops.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats = dict(tier=a.tier, pages=len(man), crops=len(rows), pages_with_crop=len({r["page_id"] for r in rows}),
                 figure_detect_recall_iou50=round(hits / len(man), 3) if man and man[0].get("fig_bbox") else None,
                 sec_per_page=round((time.time() - t0) / max(1, len(man)), 3), labels_seen=labels_seen)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"layout_{a.tier}.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="figdocs")
    ap.add_argument("--device", default="gpu:0")
    ap.add_argument("--min-score", type=float, default=0.4)
    ap.add_argument("--pad", type=int, default=12)
    ap.add_argument("--upscale", type=float, default=2.0)
    ap.add_argument("--max-side", type=int, default=2400)
    main(ap.parse_args())
