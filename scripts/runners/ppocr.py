"""PaddleOCR PP-OCRv6 (det + Japanese rec) runner.

  envs/venv-paddle/bin/python -I scripts/runners/ppocr.py --tier easy,medium,hard,figlabels [--mode page|crop] [--limit N]

kind=line images go straight to the recogniser (they are already cropped lines);
everything else goes through detection + recognition, texts joined top-to-bottom.
"""
import argparse, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(ROOT / "models" / "paddlex"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.path.insert(0, str(Path(__file__).parent))
from common import load_items, write_outputs  # noqa: E402


def main(a):
    from paddleocr import PaddleOCR, TextRecognition
    t0 = time.time()
    ocr = PaddleOCR(lang="japan", ocr_version="PP-OCRv6", use_doc_orientation_classify=False,
                    use_doc_unwarping=False, use_textline_orientation=True, device=a.device)
    rec = TextRecognition(model_name="PP-OCRv6_medium_rec", device=a.device)
    load_s = time.time() - t0
    for tier in a.tier.split(","):
        man, items = load_items(ROOT, tier, a.mode, a.limit)
        texts, t1 = {}, time.time()
        for it in items:
            path = str(ROOT / it["image"])
            if it["kind"] == "line":
                from PIL import Image
                import numpy as np
                im = np.array(Image.open(path).convert("RGB"))[:, :, ::-1]  # BGR like the pipeline
                if im.shape[0] >= 1.5 * im.shape[1]:  # same rule PaddleOCR's pipeline uses for vertical crops
                    im = np.ascontiguousarray(np.rot90(im))
                r = list(rec.predict(im))[0]
                texts[it["key"]] = r["rec_text"]
            else:
                r = list(ocr.predict(path))[0]
                texts[it["key"]] = "\n".join(r["rec_texts"])
        infer_s = time.time() - t1
        write_outputs(ROOT, "ppocrv6", tier, a.mode, man, items, texts,
                      dict(load_s=round(load_s, 1), infer_s=round(infer_s, 1), sec_per_img=round(infer_s / max(1, len(man)), 3),
                           weights_gb=0.1, device=f"{a.device} (paddle, sequential)", engine="paddleocr 3.7 / PP-OCRv6_medium"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True)
    ap.add_argument("--mode", default="page", choices=["page", "crop"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="gpu:0")
    main(ap.parse_args())
