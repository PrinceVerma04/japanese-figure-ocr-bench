"""Download Japanese OCR evaluation data (easy -> hard) and write per-tier manifests.

Each tier gets data/<tier>/images/*.png and data/<tier>/manifest.jsonl with
{id, image, gt, level, source, direction, kind}
  kind = "line" | "page" | "scene"   (selects which metric is primary)

Run with:  envs/venv-hf/bin/python -I scripts/download_datasets.py
"""
import io, json, os, random
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = DATA / "raw" / "hf"
random.seed(1234)

N_EASY = int(os.environ.get("N_EASY", 300))
N_MED = int(os.environ.get("N_MED", 150))
N_SYNTHJDOC = int(os.environ.get("N_SYNTHJDOC", 120))
N_WILD = int(os.environ.get("N_WILD", 100))
MAX_SIDE = 2000  # keep page images reasonable for every model


def dl(repo, fname):
    return hf_hub_download(repo, fname, repo_type="dataset", cache_dir=str(CACHE))


def save_img(img_bytes_or_pil, path: Path):
    im = img_bytes_or_pil if isinstance(img_bytes_or_pil, Image.Image) else Image.open(io.BytesIO(img_bytes_or_pil))
    im = im.convert("RGB")
    if max(im.size) > MAX_SIDE:
        s = MAX_SIDE / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


def write_manifest(tier, rows):
    out = DATA / tier / "manifest.jsonl"
    with open(out, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[{tier}] +{len(rows)} rows -> {out}")


def img_bytes(cell):
    return cell["bytes"] if isinstance(cell, dict) else cell


# ---------------- EASY: honmono-ocr-test (real cropped text lines) ----------------
def easy():
    repo = "eridgd/honmono-ocr-test"
    meta = [json.loads(l) for l in open(dl(repo, "test/metadata.jsonl"), encoding="utf-8")]
    quota = {"ndl_ndlocr": N_EASY // 2, "icdar_mlt": N_EASY // 4, "ndl_pdm": N_EASY - N_EASY // 2 - N_EASY // 4}
    rows = []
    for src, n in quota.items():
        pool = [m for m in meta if m.get("source") == src]
        for m in random.sample(pool, min(n, len(pool))):
            fn = m["file_name"]
            local = dl(repo, f"test/{fn}")
            rid = f"honmono_{Path(fn).stem}"
            dst = DATA / "easy" / "images" / f"{rid}.png"
            im = Image.open(local)
            vertical = src.startswith("ndl")
            if vertical:  # honmono stores (mostly vertical) NDL book lines rotated 90° CCW -> restore upright columns
                im = im.convert("RGB").rotate(-90, expand=True)
            save_img(im, dst)
            rows.append(dict(id=rid, image=str(dst.relative_to(ROOT)), gt=m["text"], level="easy",
                             source=f"honmono/{src}", direction="vertical" if vertical else "horizontal", kind="line"))
    write_manifest("easy", rows)


# ---------------- MEDIUM: JSSODa validation (synthetic pages, vertical+horizontal, 1-4 cols) ----------------
def medium():
    repo = "llm-jp/JSSODa"
    t = pq.read_table(dl(repo, "data/validation-00000-of-00001.parquet")).to_pylist()
    vert = [r for r in t if r["is_vertical"]]
    hori = [r for r in t if not r["is_vertical"]]
    pick = random.sample(vert, N_MED // 2) + random.sample(hori, N_MED - N_MED // 2)
    rows = []
    for r in pick:
        rid = f"jssoda_{r['id']}"
        dst = DATA / "medium" / "images" / f"{rid}.png"
        save_img(img_bytes(r["image"]), dst)
        rows.append(dict(id=rid, image=str(dst.relative_to(ROOT)), gt=r["text"], level="medium", source="JSSODa",
                         direction="vertical" if r["is_vertical"] else "horizontal", kind="page",
                         num_columns=r["num_columns"]))
    write_manifest("medium", rows)


# ---------------- HARD: Synth-JDoc (pages w/ embedded figures, noise) + JaWildText boards (real photos) ----------------
def hard():
    rows = []
    t = pq.read_table(dl("llm-jp/Synth-JDoc", "data/train-00000-of-00029.parquet")).to_pylist()
    # prefer noisy + multi-column pages, balanced vertical/horizontal
    t.sort(key=lambda r: (r["noise_type"], r["num_columns"]), reverse=True)
    pool_v = [r for r in t if r["is_vertical"]][: N_SYNTHJDOC * 2]
    pool_h = [r for r in t if not r["is_vertical"]][: N_SYNTHJDOC * 2]
    for r in random.sample(pool_v, N_SYNTHJDOC // 2) + random.sample(pool_h, N_SYNTHJDOC - N_SYNTHJDOC // 2):
        rid = f"synthjdoc_{r['id']}"
        dst = DATA / "hard" / "images" / f"{rid}.png"
        save_img(img_bytes(r["image"]), dst)
        rows.append(dict(id=rid, image=str(dst.relative_to(ROOT)), gt=r["text"], level="hard", source="Synth-JDoc",
                         direction="vertical" if r["is_vertical"] else "horizontal", kind="page",
                         noise_type=r["noise_type"]))

    t = pq.read_table(dl("llm-jp/jawildtext", "board_vqa/train-00000-of-00006.parquet"),
                      columns=["image_id", "polygons", "image"]).to_pylist()
    seen, uniq = set(), []
    for r in t:  # several QA rows share an image -> dedupe
        if r["image_id"] in seen or not r["polygons"]:
            continue
        seen.add(r["image_id"])
        uniq.append(r)
    for r in random.sample(uniq, min(N_WILD, len(uniq))):
        texts = [p["text"] for p in r["polygons"] if p.get("text")]
        dirs = {p.get("direction") for p in r["polygons"]}
        rid = f"jawild_{r['image_id']}"
        dst = DATA / "hard" / "images" / f"{rid}.png"
        save_img(img_bytes(r["image"]), dst)
        rows.append(dict(id=rid, image=str(dst.relative_to(ROOT)), gt="\n".join(texts), labels=texts, level="hard",
                         source="JaWildText/board", direction="mixed" if len(dirs) > 1 else (dirs.pop() or "horizontal"),
                         kind="scene"))
    write_manifest("hard", rows)


if __name__ == "__main__":
    import sys
    for fn in (sys.argv[1:] or ["easy", "medium", "hard"]):
        (DATA / fn / "manifest.jsonl").unlink(missing_ok=True)
        globals()[fn]()
