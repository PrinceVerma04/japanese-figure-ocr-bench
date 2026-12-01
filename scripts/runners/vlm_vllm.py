"""Run one VLM-based OCR model (vLLM offline engine) over a tier manifest.

  envs/venv-vllm/bin/python -I scripts/runners/vlm_vllm.py --model glm_ocr --tier figlabels [--mode page|crop] [--limit N]

Writes outputs/<model>/<tier>/<mode>/<id>.txt and _meta.json (timing, weights size).
mode=crop reads data/<tier>/crops.jsonl (made by layout_crop.py) and concatenates crop outputs per page.
"""
import argparse, base64, io, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf"))
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # FlashInfer sampler JIT-compiles with nvcc
os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")  # DeepGEMM FP8 kernels JIT-compile with nvcc

from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from common import load_items as _load_items, write_outputs  # noqa: E402


def load_items(tier, mode, limit):
    return _load_items(ROOT, tier, mode, limit)


JA_PROMPT = ("画像内のすべての文字（図中のラベル・寸法・注記を含む）を、見たとおり正確に書き起こしてください。"
             "説明や翻訳は不要です。テキストのみを出力してください。")

# key -> settings. prompt=None means the model needs a custom path (see run()).
MODELS = {
    "glm_ocr":       dict(repo="zai-org/GLM-OCR", prompt="Text Recognition:", max_len=16384),
    "paddleocr_vl":  dict(repo="PaddlePaddle/PaddleOCR-VL-1.6", prompt="OCR:", max_len=16384,
                          prompt_by_kind={"figure": "Spotting:", "scene": "Spotting:"}),
    "mineru25":      dict(repo="opendatalab/MinerU2.5-Pro-2605-1.2B", prompt=None, max_len=8192),
    # dots.ocr v1 omits text inside 'Picture' regions by design (verified with ocr/layout/spotting prompts)
    "dots_ocr":      dict(repo="dots-studio/dots.ocr", prompt="Extract the text content from this image.",
                          max_len=24000, content_format="string"),
    "qwen35_ocr_jp": dict(repo="ebinan92/Qwen3.5-ocr-jp-2b", prompt="OCR this image as HTML layout blocks with bbox and label.",
                          max_len=16384, mm_kwargs={"max_pixels": 2048 * 2048}),
    "deepseek_ocr2": dict(repo="deepseek-ai/DeepSeek-OCR-2", prompt="<image>\nFree OCR. ", max_len=8192, raw_prompt=True),
    "olmocr2":       dict(repo="allenai/olmOCR-2-7B-1025-FP8", prompt="__olmocr__", max_len=8192, longest=1288,
                          gpu_util=0.92),
    # 8B FP8 on 16 GB: lower util + fewer concurrent seqs leaves headroom for the vision encoder on big figures
    "qwen3vl8b":     dict(repo="Qwen/Qwen3-VL-8B-Instruct-FP8", prompt=JA_PROMPT, max_len=8192, gpu_util=0.88, max_num_seqs=8,
                          mm_kwargs={"max_pixels": 2048 * 2048}),
}
MAX_TOKENS = {"line": 256, "figure": 2048, "scene": 2048, "page": 6000, "figdoc": 6000}


def prep_image(path, longest=None):
    im = Image.open(ROOT / path).convert("RGB")
    if longest:
        s = longest / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    elif min(im.size) < 32:  # tiny line crops: upscale so patchifiers don't choke
        s = 32 / min(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC)
    return im


def data_url(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def weights_gb(repo):
    from huggingface_hub import HfApi
    try:
        info = HfApi().model_info(repo, files_metadata=True)
        return round(sum(s.size or 0 for s in info.siblings if s.rfilename.endswith((".safetensors", ".bin"))) / 1e9, 2)
    except Exception:
        return None


def run(args):
    cfg = MODELS[args.model]
    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm_kw = dict(model=cfg["repo"], trust_remote_code=True, max_model_len=cfg["max_len"],
                  gpu_memory_utilization=cfg.get("gpu_util", args.gpu_util), limit_mm_per_prompt={"image": 1},
                  max_num_seqs=cfg.get("max_num_seqs", args.max_num_seqs), seed=0)
    if cfg.get("mm_kwargs"):
        llm_kw["mm_processor_kwargs"] = cfg["mm_kwargs"]
    if args.model in ("qwen35_ocr_jp", "qwen3vl8b", "olmocr2", "mineru25", "dots_ocr"):
        llm_kw["limit_mm_per_prompt"] = {"image": 1, "video": 0}  # skip dummy-video profiling
    if args.model == "deepseek_ocr2":
        # vLLM 0.30's deepencoder Triton kernel reads a non-constexpr global; newer Triton rejects it by default
        os.environ["TRITON_ALLOW_NON_CONSTEXPR_GLOBALS"] = "1"
        from vllm.model_executor.models.deepseek_ocr import NGramPerReqLogitsProcessor
        llm_kw["logits_processors"] = [NGramPerReqLogitsProcessor]
        llm_kw["enable_prefix_caching"] = False
        llm_kw["mm_processor_cache_gb"] = 0
    if args.model == "mineru25":
        from mineru_vl_utils import MinerULogitsProcessor
        llm_kw["logits_processors"] = [MinerULogitsProcessor]
    llm = LLM(**llm_kw)
    load_s = time.time() - t0
    for tier in args.tier.split(","):
        run_tier(args, cfg, llm, tier, load_s)


def run_tier(args, cfg, llm, tier, load_s):
    from vllm import SamplingParams
    man, items = load_items(tier, args.mode, args.limit)
    if not items:
        print(f"[{args.model}] {tier}/{args.mode}: nothing to run")
        return
    t1 = time.time()
    texts = {}
    if args.model == "mineru25":
        from mineru_vl_utils import MinerUClient
        client = MinerUClient(backend="vllm-engine", vllm_llm=llm)
        page_like = [it for it in items if it["kind"] == "page"]
        other = [it for it in items if it["kind"] != "page"]
        if page_like:  # full document parsing: layout -> per-block recognition
            res = client.batch_two_step_extract([prep_image(it["image"]) for it in page_like])
            for it, blocks in zip(page_like, res):
                blocks = getattr(blocks, "blocks", blocks)
                texts[it["key"]] = "\n".join((b.get("content") if isinstance(b, dict) else getattr(b, "content", "")) or ""
                                              for b in blocks)
        if other:      # lines / figures / scene photos: direct text recognition
            res = client.batch_content_extract([prep_image(it["image"]) for it in other], ["text"] * len(other))
            for it, t in zip(other, res):
                texts[it["key"]] = str(t) if t is not None else ""
    else:
        by_kind = {}
        for it in items:
            by_kind.setdefault(it["kind"], []).append(it)
        for kind, its in by_kind.items():
            sp = SamplingParams(temperature=0.0, max_tokens=min(MAX_TOKENS[kind], cfg["max_len"] - 3000), repetition_penalty=1.05 if kind != "line" else 1.0,
                                skip_special_tokens=False if args.model == "paddleocr_vl" else True)
            if args.model == "deepseek_ocr2":
                sp = SamplingParams(temperature=0.0, max_tokens=min(MAX_TOKENS[kind], cfg["max_len"] - 3000), skip_special_tokens=False,
                                    extra_args=dict(ngram_size=30, window_size=90, whitelist_token_ids={128821, 128822}))
                reqs = [{"prompt": cfg["prompt"], "multi_modal_data": {"image": prep_image(it["image"])}} for it in its]
                outs = llm.generate(reqs, sp)
            else:
                prompt = cfg.get("prompt_prefix", "") + cfg.get("prompt_by_kind", {}).get(kind, cfg["prompt"])
                if prompt == "__olmocr__":
                    from olmocr.prompts import build_no_anchoring_v4_yaml_prompt
                    prompt = build_no_anchoring_v4_yaml_prompt()
                convs = [[{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": data_url(prep_image(it["image"], cfg.get("longest")))}},
                    {"type": "text", "text": prompt}]}] for it in its]
                chat_kw = {}
                if cfg.get("content_format"):
                    chat_kw["chat_template_content_format"] = cfg["content_format"]
                outs = llm.chat(convs, sp, **chat_kw)
            for it, o in zip(its, outs):
                texts[it["key"]] = o.outputs[0].text
    infer_s = time.time() - t1

    write_outputs(ROOT, args.model, tier, args.mode, man, items, texts,
                  dict(repo=cfg["repo"], load_s=round(load_s, 1), infer_s=round(infer_s, 1),
                       sec_per_img=round(infer_s / max(1, len(man)), 3), weights_gb=weights_gb(cfg["repo"]),
                       device="cuda (vLLM, batched)", engine="vllm 0.30"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--tier", required=True, help="comma-separated tiers, model is loaded once")
    ap.add_argument("--mode", default="page", choices=["page", "crop"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    run(ap.parse_args())
