"""'figdocs' tier: A4 document pages (200 dpi) = title + Japanese body text + one embedded
building-material figure with small callout labels. The figure is scaled down as it would be in a PDF.

This is the closest public stand-in for the real use case (long building-material documents where the
labels inside figures must be extracted). Key metric: label_recall on the figure labels.

Body text comes from JSSODa *train* split (horizontal samples) so it never overlaps the medium tier.

Run with:  envs/venv-hf/bin/python -I scripts/make_figdocs.py [N]
"""
import io, json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
import pyarrow.parquet as pq  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

import make_figlabels as fl  # noqa: E402

OUT = ROOT / "data" / "figdocs"
PAGE_W, PAGE_H, MARGIN = 1654, 2339, 130
TITLES = ["外壁仕様書", "断熱・防水工法の概要", "製品技術資料", "施工マニュアル", "材料仕様一覧", "標準納まり集",
          "屋根工事仕様", "内装下地工事", "防火構造の仕様", "基礎工事要領"]


def body_texts(n_needed):
    p = hf_hub_download("llm-jp/JSSODa", "data/train-00000-of-00004.parquet", repo_type="dataset",
                        cache_dir=str(ROOT / "data" / "raw" / "hf"))
    t = pq.read_table(p, columns=["text", "is_vertical"]).to_pylist()
    paras = []
    for r in t:
        if not r["is_vertical"]:
            paras += [x.strip() for x in r["text"].split("\n") if len(x.strip()) > 20]
        if len(paras) > n_needed:
            break
    random.shuffle(paras)
    return paras


def wrap(d, text, f, width):
    lines, cur = [], ""
    for ch in text:
        if d.textlength(cur + ch, font=f) > width:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return lines


def make_page(i, paras):
    page = Image.new("RGB", (PAGE_W, PAGE_H), (255, 255, 255))
    d = ImageDraw.Draw(page)
    width = PAGE_W - 2 * MARGIN
    body_size = random.choice([24, 26, 28])
    fb = fl.font(body_size)
    gt_parts = []
    y = MARGIN

    title = f"{random.randint(1, 9)}.{random.randint(1, 9)} {random.choice(TITLES)}"
    ft = fl.ImageFont.truetype(fl.FONTS[1][0], 40, index=0)
    d.text((MARGIN, y), title, font=ft, fill=(0, 0, 0))
    gt_parts.append(title)
    y += 80

    fig_img, info = fl.render_figure()
    scale = random.uniform(0.55, 0.85) * width / fig_img.width
    fig = fig_img.resize((round(fig_img.width * scale), round(fig_img.height * scale)), Image.LANCZOS)
    fig_after = random.randint(1, 2)  # number of paragraphs before the figure
    placed_fig = False
    fig_bbox = None
    n_par = 0
    while True:
        if n_par == fig_after and not placed_fig:
            if y + fig.height + 80 > PAGE_H - MARGIN:
                break
            x = MARGIN + (width - fig.width) // 2
            page.paste(fig, (x, y))
            fig_bbox = [x, y, x + fig.width, y + fig.height]
            d.rectangle([x - 1, y - 1, x + fig.width, y + fig.height], outline=(160, 160, 160))
            y += fig.height + 20
            gt_parts += info["labels"]
            placed_fig = True
            y += 30
            continue
        if not paras:
            break
        lines = wrap(d, "　" + paras.pop(), fb, width)
        need = len(lines) * int(body_size * 1.7)
        if y + need > PAGE_H - MARGIN:
            if placed_fig:
                break
            lines = lines[: max(1, (PAGE_H - MARGIN - y - fig.height - 120) // int(body_size * 1.7))]
        for ln in lines:
            d.text((MARGIN, y), ln, font=fb, fill=(0, 0, 0))
            y += int(body_size * 1.7)
        gt_parts.append("".join(lines).lstrip("　"))
        y += body_size
        n_par += 1

    degraded = random.random() < 0.3
    if degraded:  # scan-like: slight blur + JPEG
        page = page.filter(ImageFilter.GaussianBlur(0.6))
        buf = io.BytesIO()
        page.save(buf, "JPEG", quality=60)
        page = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    rid = f"figdoc_{i:04d}"
    dst = OUT / "images" / f"{rid}.png"
    page.save(dst)
    return dict(id=rid, image=str(dst.relative_to(ROOT)), gt="\n".join(gt_parts), labels=info["labels"],
                level="figdocs", source="synthetic/doc+building-figure", direction="horizontal", kind="figdoc",
                fig_bbox=fig_bbox, fig_scale=round(scale, 3), fig_type=info["fig_type"], small_text=info["small_text"],
                degraded=degraded or info["degraded"])


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    fl.random.seed(2024)
    random.seed(2024)
    paras = body_texts(n * 8)
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    with open(OUT / "manifest.jsonl", "w", encoding="utf-8") as fh:
        for i in range(n):
            fh.write(json.dumps(make_page(i, paras), ensure_ascii=False) + "\n")
    print(f"wrote {n} pages -> {OUT/'manifest.jsonl'}")
