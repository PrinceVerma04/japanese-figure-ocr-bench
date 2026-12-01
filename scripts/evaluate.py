"""Score model outputs against manifests.

outputs/<model>/<tier>/<id>.txt  +  data/<tier>/manifest.jsonl  ->  results/scores.csv, results/per_item.csv

Metrics (all after normalisation = strip markup/markdown/layout tokens, NFKC, drop whitespace):
  cer          character error rate = edit_distance(pred, gt) / len(gt)   (can exceed 1 when the model hallucinates)
  cer_capped   min(cer, 1)  - mean of this is used for ranking so one runaway output can't dominate
  line_acc     exact match rate (line tier only)
  char_p/r/f1  bag-of-characters precision / recall / F1 - order-free, fair for figures & scene text
  label_recall share of ground-truth labels found verbatim in the prediction (figure + scene tiers)

Run:  envs/venv-hf/bin/python -I scripts/evaluate.py [--models a,b] [--tiers easy,...]
      envs/venv-hf/bin/python -I scripts/evaluate.py --selftest
"""
import argparse, csv, html, json, re, statistics, sys, unicodedata
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
TIERS = ["easy", "medium", "hard", "figlabels", "figdocs"]

_PATTERNS = [
    (re.compile(r"^---\n.*?\n---\n", re.S), ""),                 # olmOCR YAML front matter
    (re.compile(r"<\|ref\|>.*?<\|/ref\|>", re.S), ""),            # DeepSeek grounding refs (label names)
    (re.compile(r"<\|det\|>.*?<\|/det\|>", re.S), ""),            # DeepSeek boxes
    (re.compile(r"<\|LOC_\d+\|>"), ""),                           # PaddleOCR-VL spotting coords
    (re.compile(r"<\|[^|>]{1,40}\|>"), ""),                       # other special tokens
    (re.compile(r"<(caption|header|footer)>|</(caption|header|footer)>"), ""),
    (re.compile(r"<[^>]{1,400}>"), ""),                           # html tags (bbox attrs live inside tags)
    (re.compile(r"!\[[^\]]*\]\([^)]*\)"), ""),                    # markdown images
    (re.compile(r"\$\$?|\\\(|\\\)|\\\[|\\\]"), ""),               # latex delimiters
    (re.compile(r"(?m)^\s{0,3}(#{1,6}|[-*+]|\d+\.|>)\s+"), ""),   # md headings / bullets / quotes
    (re.compile(r"\*\*|__|`{1,3}|~~"), ""),                       # md emphasis / code
    (re.compile(r"(?m)^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$"), ""),  # md table rules
    (re.compile(r"\|"), ""),                                      # md table pipes
]


def _json_texts(s: str):
    """If a model answered with JSON (layout/spotting output), keep only its text fields."""
    t = s.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-z]*\n?|```$", "", t).strip()
    if not t or t[0] not in "[{":
        return None
    try:
        obj = json.loads(t)
    except Exception:
        return None
    out = []

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("text", "content", "transcription") and isinstance(v, str):
                    out.append(v)
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(obj)
    return "\n".join(out)


def normalize(s: str) -> str:
    s = s or ""
    js = _json_texts(s)
    if js is not None:
        s = js
    for pat, rep in _PATTERNS:
        s = pat.sub(rep, s)
    s = html.unescape(s)
    s = unicodedata.normalize("NFKC", s)
    return re.sub(r"\s+", "", s)


def bag_prf(pred: str, gt: str):
    p, g = Counter(pred), Counter(gt)
    tp = sum((p & g).values())
    prec = tp / max(1, sum(p.values()))
    rec = tp / max(1, sum(g.values()))
    f1 = 0.0 if tp == 0 else 2 * prec * rec / (prec + rec)
    return prec, rec, f1


def score_item(row, pred_raw):
    pred, gt = normalize(pred_raw), normalize(row["gt"])
    cer = Levenshtein.distance(pred, gt) / max(1, len(gt))
    p, r, f1 = bag_prf(pred, gt)
    out = dict(id=row["id"], source=row["source"], direction=row.get("direction", ""), kind=row["kind"],
               cer=cer, cer_capped=min(cer, 1.0), char_p=p, char_r=r, char_f1=f1, empty=int(len(pred) == 0))
    if row["kind"] == "line":
        out["line_acc"] = float(pred == gt)
    labels = row.get("labels")
    if labels:
        norm = [normalize(x) for x in labels if normalize(x)]
        out["label_recall"] = sum(l in pred for l in norm) / max(1, len(norm))
    return out


def evaluate(models, tiers):
    per_item, summary = [], []
    for model_dir in sorted((ROOT / "outputs").iterdir()):
        model = model_dir.name
        if models and model not in models:
            continue
        for tier in tiers:
            for mode_dir in sorted(p for p in (model_dir / tier).glob("*") if p.is_dir()) if (model_dir / tier).exists() else []:
                mode = mode_dir.name  # "page" (whole image) or "crop" (layout-cropped figures)
                man = ROOT / "data" / tier / "manifest.jsonl"
                rows = [json.loads(l) for l in open(man, encoding="utf-8")]
                done = [r for r in rows if (mode_dir / f"{r['id']}.txt").exists()]
                if not done:
                    continue
                items = []
                for r in done:
                    it = score_item(r, (mode_dir / f"{r['id']}.txt").read_text(encoding="utf-8", errors="replace"))
                    it.update(model=model, tier=tier, mode=mode)
                    items.append(it)
                per_item += items
                meta = {}
                if (mode_dir / "_meta.json").exists():
                    meta = json.loads((mode_dir / "_meta.json").read_text())
                agg = dict(model=model, tier=tier, mode=mode, n=len(items), n_total=len(rows))
                for k in ["cer", "cer_capped", "char_p", "char_r", "char_f1", "line_acc", "label_recall", "empty"]:
                    vals = [it[k] for it in items if k in it]
                    if vals:
                        agg[k] = round(statistics.mean(vals), 4)
                agg["sec_per_img"] = meta.get("sec_per_img")
                agg["weights_gb"] = meta.get("weights_gb")
                agg["device"] = meta.get("device")
                summary.append(agg)
                print(f"{model:18s} {tier:10s} {mode:5s} n={len(items):4d} " +
                      " ".join(f"{k}={agg[k]}" for k in ["cer_capped", "char_f1", "line_acc", "label_recall"] if k in agg))
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    for name, rows in [("scores.csv", summary), ("per_item.csv", per_item)]:
        if not rows:
            continue
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(res / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    print(f"wrote {res/'scores.csv'} ({len(summary)} rows)")


def selftest():
    row = dict(id="x", source="t", kind="figure", gt="石膏ボード t=12.5\n断熱材", labels=["石膏ボード t=12.5", "断熱材"])
    perfect = score_item(row, row["gt"])
    assert perfect["cer"] == 0 and perfect["char_f1"] == 1 and perfect["label_recall"] == 1, perfect
    empty = score_item(row, "")
    assert empty["cer"] == 1 and empty["char_f1"] == 0 and empty["label_recall"] == 0, empty
    md = score_item(row, "## 図\n| **石膏ボード** t=12.5 | <div data-bbox='1 2 3 4'>断熱材</div> |\n|---|---|")
    assert md["label_recall"] == 1, (md, normalize("## 図\n| **石膏ボード** t=12.5 |"))
    olm = score_item(row, "---\nprimary_language: ja\nis_table: false\n---\n石膏ボード t=12.5\n断熱材")
    assert olm["cer"] == 0, olm
    ds = score_item(row, "<|ref|>text<|/ref|><|det|>[[1,2,3,4]]<|/det|>\n石膏ボード t=12.5 断熱材")
    assert ds["cer"] == 0, (ds, normalize("<|ref|>text<|/ref|><|det|>[[1,2,3,4]]<|/det|>\n石膏ボード t=12.5 断熱材"))
    js = score_item(row, '[{"bbox": [1, 2, 3, 4], "category": "Text", "text": "石膏ボード t=12.5"}, {"bbox": [5,6,7,8], "text": "断熱材"}]')
    assert js["cer"] == 0, js
    full = score_item(dict(id="y", source="t", kind="line", gt="ＡＢＣ１２３"), "ABC123")  # NFKC folds width
    assert full["line_acc"] == 1, full
    print("selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="")
    ap.add_argument("--tiers", default=",".join(TIERS))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        sys.exit()
    evaluate([m for m in a.models.split(",") if m], [t for t in a.tiers.split(",") if t])
