"""Shared helpers for all runners (pure stdlib so every venv can import it)."""
import json
from pathlib import Path


def load_items(root: Path, tier: str, mode: str, limit: int = 0):
    """Return (manifest rows, work items). In crop mode work items are layout crops from data/<tier>/crops.jsonl."""
    man = [json.loads(l) for l in open(root / "data" / tier / "manifest.jsonl", encoding="utf-8")]
    if limit:
        man = man[:limit]
    if mode == "page":
        return man, [dict(key=r["id"], page=r["id"], image=r["image"], kind=r["kind"]) for r in man]
    kinds = {r["id"]: r["kind"] for r in man}
    crops = [json.loads(l) for l in open(root / "data" / tier / "crops.jsonl", encoding="utf-8")]
    # crops are OCR'd as figures regardless of page kind
    return man, [dict(key=c["crop_id"], page=c["page_id"], image=c["image"], kind="figure")
                 for c in crops if c["page_id"] in kinds]


def write_outputs(root: Path, model: str, tier: str, mode: str, man, items, texts: dict, meta: dict):
    out_dir = root / "outputs" / model / tier / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    per_page = {}
    for it in items:
        per_page.setdefault(it["page"], []).append(texts.get(it["key"], "") or "")
    for r in man:  # pages with no crop get an empty prediction (counts as a miss)
        (out_dir / f"{r['id']}.txt").write_text("\n".join(per_page.get(r["id"], [""])), encoding="utf-8")
    meta = dict(model=model, tier=tier, mode=mode, n_pages=len(man), n_requests=len(items), **meta)
    (out_dir / "_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps(meta, ensure_ascii=False))
