"""Build results/report.md (+ charts) from results/scores.csv and results/per_item.csv.

Run:  envs/venv-hf/bin/python -I scripts/report.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

MODELS = {  # key: (display name, params, licence, light->heavy order)
    "ndlocr_lite":   ("NDLOCR-Lite v2 (NDL)", "tiny/CPU", "CC BY 4.0 (layout backbone: DINOv3 licence)", 1),
    "ppocrv6":       ("PaddleOCR PP-OCRv6 medium", "~0.1B", "Apache-2.0", 2),
    "glm_ocr":       ("GLM-OCR", "0.9B", "MIT", 3),
    "paddleocr_vl":  ("PaddleOCR-VL-1.6", "0.9B", "Apache-2.0", 4),
    "mineru25":      ("MinerU2.5-Pro-2605", "1.2B", "Apache-2.0", 5),
    "dots_ocr":      ("dots.ocr", "1.7B", "MIT", 6),
    "qwen35_ocr_jp": ("Qwen3.5-OCR-JP-2B", "2B", "Apache-2.0", 7),
    "deepseek_ocr2": ("DeepSeek-OCR-2", "3B", "Apache-2.0", 8),
    "olmocr2":       ("olmOCR-2-7B (FP8)", "7B", "Apache-2.0", 9),
    "qwen3vl8b":     ("Qwen3-VL-8B-Instruct (FP8)", "8B", "Apache-2.0", 10),
}
# primary metric per tier (higher = better)
PRIMARY = {"easy": ("acc_1mcer", "1 - CER"), "medium": ("acc_1mcer", "1 - CER"), "hard": ("char_f1", "char F1"),
           "figlabels": ("label_recall", "label recall"), "figdocs": ("label_recall", "figure-label recall")}
TIER_DESC = {
    "easy": "real cropped text lines (honmono: NDL print + ICDAR scene), 300",
    "medium": "synthetic full pages, 1-4 columns, half vertical 縦書き (JSSODa), 150",
    "hard": "noisy multi-column pages with embedded images (Synth-JDoc, 120) + real signboard photos (JaWildText, 100)",
    "figlabels": "synthetic building-material drawings with callout labels, 300",
    "figdocs": "A4 document pages with an embedded, down-scaled building figure, 100 (target use case)",
}


def fmt(v, pct=True):
    if pd.isna(v):
        return "–"
    return f"{100 * v:.1f}" if pct else f"{v:.2f}"


def main():
    df = pd.read_csv(RES / "scores.csv")
    df["acc_1mcer"] = 1 - df["cer_capped"]
    df["name"] = df["model"].map(lambda m: MODELS.get(m, (m,))[0])
    df["order"] = df["model"].map(lambda m: MODELS.get(m, (0, 0, 0, 99))[3])
    page = df[df["mode"] == "page"]
    L = ["# Japanese OCR benchmark: building-material documents and figure labels", ""]
    L += ["All numbers are percentages; higher is better. **1 − CER** uses CER capped at 1 per item. "
          "**char F1** is order-free character overlap. **label recall** is the share of figure labels reproduced verbatim "
          "after normalisation: NFKC, markup stripped, whitespace removed.", ""]

    if (RES / "findings.md").exists():  # hand-written conclusions, kept in sync with the numbers below
        L += [(RES / "findings.md").read_text(encoding="utf-8"), ""]

    # overall table
    rows = []
    for m, g in page.groupby("model"):
        r = {"model": m}
        for t, (col, _) in PRIMARY.items():
            x = g[g["tier"] == t]
            r[t] = x[col].iloc[0] if len(x) and col in x else float("nan")
        crop = df[(df["model"] == m) & (df["tier"] == "figdocs") & (df["mode"] == "crop")]
        r["figdocs_crop"] = crop["label_recall"].iloc[0] if len(crop) else float("nan")
        sp = g["sec_per_img"].dropna()
        r["sec"] = sp.mean() if len(sp) else float("nan")
        rows.append(r)
    ov = pd.DataFrame(rows)
    ov["overall"] = ov[list(PRIMARY)].mean(axis=1, skipna=False)
    ov["best_fig"] = ov[["figdocs", "figdocs_crop"]].max(axis=1)
    ov = ov.sort_values("overall", ascending=False)
    L += ["## Overall ranking", "",
          "| # | Model | Size | Licence | Easy lines | Medium pages | Hard | Figure labels | Doc page → figure labels (full page) | (layout crop) | Overall | s/img |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(ov.itertuples(), 1):
        name, size, lic, _ = MODELS.get(r.model, (r.model, "?", "?", 0))
        L.append(f"| {i} | {name} | {size} | {lic} | {fmt(r.easy)} | {fmt(r.medium)} | {fmt(r.hard)} | {fmt(r.figlabels)} | "
                 f"{fmt(r.figdocs)} | {fmt(r.figdocs_crop)} | **{fmt(r.overall)}** | {fmt(r.sec, False)} |")
    L += ["", "Overall is the mean of the five full-page tier metrics. s/img is the mean wall time per image across tiers. "
          "vLLM models run batched on the RTX 5080, Paddle runs sequentially on the GPU, and NDLOCR-Lite runs on the CPU.", ""]

    lay = RES / "layout_figdocs.json"
    if lay.exists():
        j = json.loads(lay.read_text())
        L += [f"Layout model (PP-DocLayoutV3) found the embedded figure on **{100*j['figure_detect_recall_iou50']:.0f}%** of figdocs pages "
              f"(IoU ≥ 0.5) at {j['sec_per_page']} s/page.", ""]

    # per-tier detail
    L += ["## Per-tier detail", ""]
    for t, (col, label) in PRIMARY.items():
        g = df[df["tier"] == t].sort_values(["mode", col], ascending=[False, False])
        if g.empty:
            continue
        L += [f"### {t}: {TIER_DESC[t]}", "", "| Model | mode | n | 1−CER | char P | char R | char F1 | line acc | label recall | empty out |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in g.itertuples():
            L.append(f"| {r.name} | {r.mode} | {r.n} | {fmt(r.acc_1mcer)} | {fmt(r.char_p)} | {fmt(r.char_r)} | {fmt(r.char_f1)} | "
                     f"{fmt(getattr(r, 'line_acc', float('nan')))} | {fmt(getattr(r, 'label_recall', float('nan')))} | {fmt(r.empty)} |")
        L.append("")

    # breakdowns from per-item
    pi_path = RES / "per_item.csv"
    if pi_path.exists():
        pi = pd.read_csv(pi_path)
        pi["name"] = pi["model"].map(lambda m: MODELS.get(m, (m,))[0])
        med = pi[(pi["tier"] == "medium") & (pi["mode"] == "page")]
        if len(med):
            piv = (1 - med.pivot_table(index="name", columns="direction", values="cer_capped", aggfunc="mean")).round(3) * 100
            L += ["## Vertical (縦書き) vs horizontal, medium tier, 1 − CER", "", piv.to_markdown(), ""]
        hard = pi[(pi["tier"] == "hard") & (pi["mode"] == "page")]
        if len(hard):
            piv = (hard.pivot_table(index="name", columns="source", values="char_f1", aggfunc="mean")).round(3) * 100
            L += ["## Hard tier by source, char F1", "", piv.to_markdown(), ""]

        # most-missed labels for the best figdocs model
        man = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/figdocs/manifest.jsonl", encoding="utf-8")}
        small = pi[(pi["tier"] == "figdocs")].copy()
        if len(small):
            small["small_text"] = small["id"].map(lambda i: man[i].get("small_text"))
            small["degraded"] = small["id"].map(lambda i: man[i].get("degraded"))
            small["fig_scale<0.7"] = small["id"].map(lambda i: man[i].get("fig_scale", 1) < 0.7)
            for col in ["small_text", "degraded", "fig_scale<0.7"]:
                piv = (small.pivot_table(index=["name", "mode"], columns=col, values="label_recall", aggfunc="mean") * 100).round(1)
                L += [f"## figdocs label recall split by `{col}`", "", piv.to_markdown(), ""]

    # chart: accuracy vs speed
    fig, ax = plt.subplots(figsize=(8, 5))
    for r in ov.itertuples():
        ax.scatter(r.sec, 100 * r.best_fig, s=60)
        ax.annotate(MODELS.get(r.model, (r.model,))[0], (r.sec, 100 * r.best_fig), fontsize=8, xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator
    ax.xaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.3, 0.5, 1, 2, 5]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["0.1", "0.2", "0.3", "0.5", "1", "2", "5"])
    ax.set_xlabel("seconds per image (log)")
    ax.set_ylabel("figure-label recall on doc pages, best mode (%)")
    ax.set_title("Accuracy vs speed: figure labels in documents")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "accuracy_vs_speed.png", dpi=150)
    L += ["## Accuracy vs speed", "", "![accuracy vs speed](accuracy_vs_speed.png)", ""]

    (RES / "report.md").write_text("\n".join(L), encoding="utf-8")
    ov.to_csv(RES / "overall.csv", index=False)
    print(f"wrote {RES/'report.md'}")


if __name__ == "__main__":
    main()
