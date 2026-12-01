"""NDLOCR-Lite runner (CPU, ONNX). Calls the ndlocr-lite CLI once per tier on a directory of symlinked images.

  envs/venv-ndl/bin/python -I scripts/runners/ndl.py --tier easy,medium,hard,figlabels [--mode page|crop] [--limit N]
"""
import argparse, shutil, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from common import load_items, write_outputs  # noqa: E402

CLI = Path(sys.executable).parent / "ndlocr-lite"


def main(a):
    for tier in a.tier.split(","):
        man, items = load_items(ROOT, tier, a.mode, a.limit)
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td) / "src", Path(td) / "out"
            src.mkdir()
            ext = {}
            for it in items:
                p = ROOT / it["image"]
                if it["kind"] == "line":  # tight line crops: add white margin so NDL's page-layout detector fires
                    from PIL import Image
                    im = Image.open(p).convert("RGB")
                    m = max(16, im.height // 2)
                    canvas = Image.new("RGB", (im.width + 2 * m, im.height + 2 * m), (255, 255, 255))
                    canvas.paste(im, (m, m))
                    canvas.save(src / f"{it['key']}.png")
                else:
                    (src / f"{it['key']}{p.suffix}").symlink_to(p)
            t1 = time.time()
            subprocess.run([str(CLI), "--sourcedir", str(src), "--output", str(out), "--device", "cpu"],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            infer_s = time.time() - t1
            texts = {}
            for it in items:
                f = out / f"{it['key']}.txt"
                texts[it["key"]] = f.read_text(encoding="utf-8") if f.exists() else ""
        write_outputs(ROOT, "ndlocr_lite", tier, a.mode, man, items, texts,
                      dict(load_s=0, infer_s=round(infer_s, 1), sec_per_img=round(infer_s / max(1, len(man)), 3),
                           weights_gb=0.15, device="cpu (onnxruntime, sequential)", engine="ndlocr-lite v2"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True)
    ap.add_argument("--mode", default="page", choices=["page", "crop"])
    ap.add_argument("--limit", type=int, default=0)
    main(ap.parse_args())
