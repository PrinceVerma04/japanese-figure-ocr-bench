"""Synthetic 'building-material figure' set: line-art diagrams with Japanese callout labels.

Stands in for figures from building-material catalogues and specs (wall/roof/floor sections,
product sketches) until real documents are added to data/own_docs/.

Ground truth = the exact list of label strings drawn in the image (data/figlabels/manifest.jsonl,
field `labels`). Evaluation uses label recall/precision, so reading order does not matter.

Run with:  envs/venv-hf/bin/python -I scripts/make_figlabels.py [N]
"""
import io, json, math, random, sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "figlabels"
random.seed(7)

FONTS = [
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 0),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 0),
    ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 0),
]

MATERIALS = """石膏ボード 強化石膏ボード 構造用合板 断熱材 高性能グラスウール ロックウール 押出法ポリスチレンフォーム
硬質ウレタンフォーム 透湿防水シート 防湿フィルム 通気胴縁 胴縁 間柱 柱 土台 基礎 鉄筋コンクリート 捨てコンクリート
砕石 防湿シート 窯業系サイディング 金属サイディング ALCパネル 押出成形セメント板 モルタル 仕上塗材 下地調整材
シーリング材 バックアップ材 水切り 野地板 アスファルトルーフィング 化粧スレート ガルバリウム鋼板 垂木 母屋 小屋梁
野縁 ビニルクロス フローリング 根太 大引 鋼製束 遮音シート 耐火被覆 軽量鉄骨下地 スタッド ランナー 複層ガラス
ウレタン塗膜防水 保護コンクリート 伸縮目地 笠木 気密テープ 防蟻処理 基礎パッキン アンカーボルト ホールダウン金物
化粧ケイ酸カルシウム板 繊維強化セメント板 吸音材 床下地合板 置床システム 防振ゴム""".split()

SPECS = ["t=12.5", "t=9.5", "t=15", "t=50", "t=100", "厚さ15mm", "@455", "@303", "@910", "910×1820",
         "D13@200", "D10", "45×105", "105角", "16K", "24K", "GL±0", "FL+500", "不燃材料", "準不燃材料",
         "NM-8619", "QM-0118", "JIS A 6901", "2層張り", "現場発泡", "防錆塗装", "W=60", "φ12", "L=300"]

CAPTIONS = ["外壁断面詳細図", "屋根断面詳細図", "床断面詳細図", "間仕切壁詳細図", "基礎断面図", "製品寸法図",
            "取付要領図", "納まり詳細図", "施工手順図"]


def font(size):
    path, idx = random.choice(FONTS)
    return ImageFont.truetype(path, size, index=idx)


def hatch(d, box, kind):
    """Draw a hatch pattern clipped to `box` (drawn on a sub-image, then pasted)."""
    if kind is None:
        return
    bx0, by0, bx1, by1 = (int(v) for v in box)
    sub = Image.new("RGB", (max(1, bx1 - bx0 - 3), max(1, by1 - by0 - 3)), (255, 255, 255))
    _hatch(ImageDraw.Draw(sub), (0, 0, sub.width, sub.height), kind)
    d._image.paste(sub, (bx0 + 2, by0 + 2))


def _hatch(d, box, kind):
    x0, y0, x1, y1 = box
    c = (90, 90, 90)
    if kind == "diag":
        for k in range(int(x0) - int(y1 - y0), int(x1), 10):
            d.line([(k, y1), (k + (y1 - y0), y0)], fill=c, width=1)
    elif kind == "zigzag":  # insulation
        step = 14
        pts = []
        for i, y in enumerate(range(int(y0), int(y1), step)):
            pts.append((x0 + 2 if i % 2 else x1 - 2, y))
        if len(pts) > 1:
            d.line(pts, fill=c, width=1)
    elif kind == "dots":  # concrete
        for _ in range(int((x1 - x0) * (y1 - y0) / 180)):
            x, y = random.uniform(x0, x1), random.uniform(y0, y1)
            d.ellipse([x, y, x + 2, y + 2], fill=c)
    elif kind == "grain":  # wood
        for y in range(int(y0) + 4, int(y1), 7):
            d.arc([x0, y - 6, x1, y + 6], 0, 180, fill=c)


def draw_section(d, W, H, vertical_layers):
    """Draw a layered section (wall if vertical_layers else floor/roof). Returns anchor points per layer."""
    n = random.randint(4, 8)
    anchors = []
    if vertical_layers:
        x, y0, y1 = W * 0.38, H * 0.12, H * 0.88
        for _ in range(n):
            w = random.choice([8, 12, 18, 30, 60, 90])
            box = (x, y0, x + w, y1)
            d.rectangle(box, outline=(0, 0, 0), width=2)
            hatch(d, box, random.choice(["diag", "zigzag", "dots", "grain", None]))
            anchors.append((x + w / 2, random.uniform(y0 + 40, y1 - 40)))
            x += w
    else:
        y, x0, x1 = H * 0.32, W * 0.12, W * 0.88
        if random.random() < 0.5:  # pitched roof
            d.line([(x0, y + 60), ((x0 + x1) / 2, y - 80), (x1, y + 60)], fill=(0, 0, 0), width=2)
        for _ in range(n):
            h = random.choice([8, 12, 18, 30, 50])
            box = (x0, y, x1, y + h)
            d.rectangle(box, outline=(0, 0, 0), width=2)
            hatch(d, box, random.choice(["diag", "zigzag", "dots", "grain", None]))
            anchors.append((random.uniform(x0 + 60, x1 - 60), y + h / 2))
            y += h
    return anchors


def draw_product(d, W, H):
    x0, y0 = W * 0.3, H * 0.3
    w, h, dep = W * 0.35, H * 0.3, 60
    d.rectangle([x0, y0, x0 + w, y0 + h], outline=(0, 0, 0), width=2)
    d.polygon([(x0, y0), (x0 + dep, y0 - dep), (x0 + w + dep, y0 - dep), (x0 + w, y0)], outline=(0, 0, 0))
    d.polygon([(x0 + w, y0), (x0 + w + dep, y0 - dep), (x0 + w + dep, y0 + h - dep), (x0 + w, y0 + h)], outline=(0, 0, 0))
    for _ in range(random.randint(1, 3)):
        yy = random.uniform(y0 + 10, y0 + h - 10)
        d.line([(x0, yy), (x0 + w, yy)], fill=(60, 60, 60), width=1)
    return [(random.uniform(x0 + 10, x0 + w - 10), random.uniform(y0 + 10, y0 + h - 10)) for _ in range(8)]


def text_size(d, s, f, vertical):
    if vertical:
        ws = [d.textbbox((0, 0), ch, font=f) for ch in s]
        return max(b[2] - b[0] for b in ws), sum(b[3] - b[1] + 3 for b in ws)
    b = d.textbbox((0, 0), s, font=f)
    return b[2] - b[0], b[3] - b[1]


def draw_text(d, xy, s, f, vertical):
    x, y = xy
    if not vertical:
        d.text((x, y), s, font=f, fill=(0, 0, 0))
        return
    for ch in s:  # 縦書き: one char per row; rotate ASCII-ish chars would be more faithful, keep simple
        b = d.textbbox((0, 0), ch, font=f)
        d.text((x, y - b[1]), ch, font=f, fill=(0, 0, 0))
        y += b[3] - b[1] + 3


def render_figure():
    W, H = random.choice([(1400, 1000), (1200, 1200), (1600, 1000)])
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    kind = random.choice(["wall", "floor", "product"])
    anchors = draw_section(d, W, H, True) if kind == "wall" else (draw_section(d, W, H, False) if kind == "floor" else draw_product(d, W, H))

    from PIL import ImageOps
    art = ImageOps.invert(img.convert("L")).getbbox()  # drawing extent so labels stay outside it
    labels, placed = [], ([(art[0] - 8, art[1] - 8, art[2] + 8, art[3] + 8)] if art else [])
    extra = []  # dimension text + caption, drawn first so labels avoid them
    if random.random() < 0.6:
        dim = random.choice(["455", "910", "1,820", "2,400", "303", "1,000", "120", "3,640"])
        f = font(random.randint(14, 20))
        y = H - 60
        x0, x1 = W * 0.3, W * 0.7
        d.line([(x0, y), (x1, y)], fill=(0, 0, 0), width=1)
        for xx in (x0, x1):
            d.line([(xx, y - 10), (xx, y + 10)], fill=(0, 0, 0), width=1)
        tw, th = text_size(d, dim, f, False)
        d.text(((x0 + x1 - tw) / 2, y - th - 8), dim, font=f, fill=(0, 0, 0))
        placed.append((x0 - 10, y - th - 20, x1 + 10, y + 14))
        extra.append(dim)

    if random.random() < 0.5:
        cap = f"図{random.randint(1, 12)} {random.choice(CAPTIONS)}"
        f = font(22)
        tw, th = text_size(d, cap, f, False)
        d.text(((W - tw) / 2, 8), cap, font=f, fill=(0, 0, 0))
        placed.append(((W - tw) / 2 - 10, 0, (W + tw) / 2 + 10, th + 24))
        extra.append(cap)
    n_lab = random.randint(4, min(10, len(anchors) + 3))
    terms = random.sample(MATERIALS, n_lab)
    small = random.random() < 0.35
    for k, term in enumerate(terms):
        s = term + (" " + random.choice(SPECS) if random.random() < 0.5 else "")
        vertical = random.random() < 0.15 and len(s) <= 10 and " " not in s
        f = font(random.randint(13, 18) if small else random.randint(18, 30))
        tw, th = text_size(d, s, f, vertical)
        ax, ay = anchors[k % len(anchors)]
        for _try in range(40):  # place label in free space at the left/right margins or top/bottom
            side = random.choice(["L", "R", "T", "B"])
            if side == "L":
                x, y = random.uniform(20, max(21, W * 0.32 - tw)), random.uniform(20, H - th - 20)
            elif side == "R":
                x, y = random.uniform(W * 0.68, max(W * 0.68 + 1, W - tw - 20)), random.uniform(20, H - th - 20)
            elif side == "T":
                x, y = random.uniform(20, max(21, W - tw - 20)), random.uniform(20, max(21, H * 0.1))
            else:
                x, y = random.uniform(20, max(21, W - tw - 20)), random.uniform(H * 0.9, max(H * 0.9 + 1, H - th - 10))
            box = (x - 6, y - 6, x + tw + 6, y + th + 6)
            if box[0] > 4 and box[1] > 4 and box[2] < W - 8 and box[3] < H - 8 and all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3] for b in placed):
                break
        else:
            continue
        placed.append(box)
        draw_text(d, (x, y), s, f, vertical)
        if random.random() < 0.25:
            d.rectangle(box, outline=(0, 0, 0), width=1)
        # leader line + arrowhead/dot to the anchor
        lx = box[2] if x + tw / 2 < ax else box[0]
        ly = (box[1] + box[3]) / 2
        d.line([(lx, ly), (ax, ay)], fill=(0, 0, 0), width=1)
        d.ellipse([ax - 3, ay - 3, ax + 3, ay + 3], fill=(0, 0, 0))
        labels.append(s)


    labels.extend(extra)

    # degradations: slight rotation, blur, JPEG (scan-like)
    noise = random.random()
    if noise < 0.4:
        img = img.rotate(random.uniform(-2, 2), fillcolor=(255, 255, 255), expand=False)
        img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 0.9)))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=random.randint(35, 70))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return img, dict(labels=labels, fig_type=kind, small_text=small, degraded=noise < 0.4)


def make_one(i):
    img, info = render_figure()
    rid = f"figlabel_{i:04d}"
    dst = OUT / "images" / f"{rid}.png"
    img.save(dst)
    return dict(id=rid, image=str(dst.relative_to(ROOT)), gt="\n".join(info["labels"]), level="figlabels",
                source="synthetic/building-figure", direction="mixed", kind="figure", **info)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    with open(OUT / "manifest.jsonl", "w", encoding="utf-8") as fh:
        for i in range(n):
            fh.write(json.dumps(make_one(i), ensure_ascii=False) + "\n")
    print(f"wrote {n} figures -> {OUT/'manifest.jsonl'}")
