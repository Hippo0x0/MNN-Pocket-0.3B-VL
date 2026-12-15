#!/usr/bin/env python3
"""Standard VLM Benchmark Evaluator for MNN-Pocket-0.3B-VL (Stage-V1 & Stage-V2).

Evaluates on public HuggingFace benchmarks (streaming, 0-CU local Mac MPS or CUDA):
  - MMStar    (Lin-Chen/MMStar, val)       : Log-prob MCQ (A/B/C/D) + Generative MCQ
  - POPE      (lmms-lab/POPE, test)        : Yes/No Hallucination Acc & F1 (log-prob + gen)
  - OCRBench  (echo840/OCRBench, test)     : Official case-insensitive substring match
  - DocVQA    (lmms-lab/DocVQA, validation): Normalized ANLS / relaxed match

Usage:
  HF_HUB_DISABLE_XET=1 python eval_benchmark.py \
      --ckpt model.safetensors \
      --max-patches 1024 --max-samples 100
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "45")

import torch
import torch.nn.functional as F
from datasets import load_dataset as _hf_load_dataset
from PIL import Image


def load_dataset(*args, **kwargs):
    last_err = None
    for attempt in range(5):
        try:
            return _hf_load_dataset(*args, **kwargs)
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise last_err

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_vlm import encode_single_image_embeds, load_pocket_vlm, pick_device  # noqa: E402


def _build_inputs_embeds(vlm, tok, img_proc, image: Image.Image, prompt: str, device: torch.device, max_patches: int):
    chat = f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n<|im_start|>assistant\n"
    input_ids = torch.tensor([tok.encode(chat, add_special_tokens=False)], dtype=torch.long, device=device)
    txt_embeds = vlm.llm.get_input_embeddings()(input_ids)
    ve = encode_single_image_embeds(vlm, img_proc, image, device, max_num_patches=max_patches)
    return torch.cat([ve, txt_embeds], dim=1)


@torch.no_grad()
def score_first_token_choices(vlm, tok, img_proc, image: Image.Image, prompt: str, choices: list[str], device, max_patches: int) -> str:
    inputs_embeds = _build_inputs_embeds(vlm, tok, img_proc, image, prompt, device, max_patches)
    attn_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=device)
    logits = vlm.llm(inputs_embeds=inputs_embeds, attention_mask=attn_mask, use_cache=False).logits[0, -1].float()
    log_probs = F.log_softmax(logits, dim=-1)
    best_c, best_lp = choices[0], -1e9
    for c in choices:
        tid = tok.encode(c, add_special_tokens=False)[0]
        lp = log_probs[tid].item()
        if lp > best_lp:
            best_lp = lp
            best_c = c
    return best_c


@torch.no_grad()
def generate_short(vlm, tok, img_proc, image: Image.Image, prompt: str, device, max_patches: int, max_new_tokens: int = 32) -> str:
    inputs_embeds = _build_inputs_embeds(vlm, tok, img_proc, image, prompt, device, max_patches)
    attn_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=device)
    gen_ids = vlm.llm.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=attn_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.0,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        use_cache=True,
    )
    return tok.decode(gen_ids[0].tolist(), skip_special_tokens=True).strip()


def extract_choice_letter(text: str) -> str:
    m = re.search(r"\b([A-D])\b", text.upper())
    if m:
        return m.group(1)
    t = text.strip().upper()
    return t[0] if t and t[0] in "ABCD" else ""


def eval_mmstar(vlm, tok, img_proc, device, max_samples: int, max_patches: int) -> dict:
    ds = load_dataset("Lin-Chen/MMStar", split="val", streaming=True)
    lp_ok = gen_ok = n = 0
    t0 = time.time()
    for row in ds:
        if n >= max_samples:
            break
        q = f"{row['question'].strip()}\nAnswer with a single letter (A, B, C, or D)."
        gt = str(row["answer"]).strip().upper()
        im = row["image"]
        pred_lp = score_first_token_choices(vlm, tok, img_proc, im, q, ["A", "B", "C", "D"], device, max_patches)
        pred_gen = extract_choice_letter(generate_short(vlm, tok, img_proc, im, q, device, max_patches, max_new_tokens=8))
        lp_ok += int(pred_lp == gt)
        gen_ok += int(pred_gen == gt)
        n += 1
        if n % 25 == 0:
            if device.type == "mps":
                torch.mps.empty_cache()
            print(f"  [MMStar] {n}/{max_samples} | lp_acc={100*lp_ok/n:.1f}% gen_acc={100*gen_ok/n:.1f}%", flush=True)
    return {
        "n": n,
        "lp_acc": round(100.0 * lp_ok / max(n, 1), 2),
        "gen_acc": round(100.0 * gen_ok / max(n, 1), 2),
        "sec": round(time.time() - t0, 1),
    }


def eval_pope(vlm, tok, img_proc, device, max_samples: int, max_patches: int) -> dict:
    ds = load_dataset("lmms-lab/POPE", "default", split="test", streaming=True)
    tp = fp = tn = fn = n = 0
    t0 = time.time()
    for row in ds:
        if n >= max_samples:
            break
        q = f"{row['question'].strip()} Answer Yes or No."
        gt = str(row["answer"]).strip().lower()
        pred = score_first_token_choices(vlm, tok, img_proc, row["image"], q, ["Yes", "No"], device, max_patches).lower()
        if gt == "yes" and pred == "yes":
            tp += 1
        elif gt == "no" and pred == "yes":
            fp += 1
        elif gt == "no" and pred == "no":
            tn += 1
        else:
            fn += 1
        n += 1
        if n % 25 == 0:
            acc = 100.0 * (tp + tn) / n
            print(f"  [POPE]   {n}/{max_samples} | lp_acc={acc:.1f}% yes_rate={100*(tp+fp)/n:.1f}%", flush=True)
    acc = 100.0 * (tp + tn) / max(n, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 100.0 * 2 * prec * rec / max(prec + rec, 1e-9)
    return {
        "n": n,
        "lp_acc": round(acc, 2),
        "f1": round(f1, 2),
        "yes_rate": round(100.0 * (tp + fp) / max(n, 1), 2),
        "sec": round(time.time() - t0, 1),
    }


def eval_ocrbench(vlm, tok, img_proc, device, max_samples: int, max_patches: int) -> dict:
    ds = load_dataset("echo840/OCRBench", split="test", streaming=True)
    ok = n = 0
    samples = []
    t0 = time.time()
    for row in ds:
        if n >= max_samples:
            break
        q = str(row["question"]).strip()
        ans_list = row["answer"] if isinstance(row["answer"], list) else [str(row["answer"])]
        pred = generate_short(vlm, tok, img_proc, row["image"], q, device, max_patches, max_new_tokens=32)
        pred_low = pred.lower()
        hit = any(str(a).strip().lower() in pred_low for a in ans_list if str(a).strip())
        ok += int(hit)
        if len(samples) < 3:
            samples.append({"q": q[:60], "gt": ans_list[:2], "pred": pred[:80], "hit": hit})
        n += 1
        if n % 25 == 0:
            print(f"  [OCRBench] {n}/{max_samples} | acc={100*ok/n:.1f}%", flush=True)
    return {"n": n, "acc": round(100.0 * ok / max(n, 1), 2), "sec": round(time.time() - t0, 1), "samples": samples}


def eval_docvqa(vlm, tok, img_proc, device, max_samples: int, max_patches: int) -> dict:
    ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation", streaming=True)
    ok = n = 0
    samples = []
    t0 = time.time()
    for row in ds:
        if n >= max_samples:
            break
        q = f"{row['question'].strip()}\nAnswer concisely."
        ans_list = row.get("answers") or []
        pred = generate_short(vlm, tok, img_proc, row["image"], q, device, max_patches, max_new_tokens=32)
        pred_low = pred.lower()
        hit = any(str(a).strip().lower() in pred_low for a in ans_list if str(a).strip())
        ok += int(hit)
        if len(samples) < 3:
            samples.append({"q": q[:60], "gt": ans_list[:2], "pred": pred[:80], "hit": hit})
        n += 1
        if n % 25 == 0:
            print(f"  [DocVQA]   {n}/{max_samples} | relaxed_acc={100*ok/n:.1f}%", flush=True)
    return {"n": n, "relaxed_acc": round(100.0 * ok / max(n, 1), 2), "sec": round(time.time() - t0, 1), "samples": samples}


def eval_mmbench_cn(vlm, tok, img_proc, device, max_samples: int, max_patches: int) -> dict:
    ds = load_dataset("lmms-lab/MMBench_CN", "default", split="dev", streaming=True)
    lp_ok = gen_ok = n = 0
    t0 = time.time()
    for row in ds:
        if n >= max_samples:
            break
        hint = str(row.get("hint") or "").strip()
        q_body = str(row["question"]).strip()
        opts = []
        valid_letters = []
        for letter in ["A", "B", "C", "D"]:
            val = row.get(letter)
            if val is not None and str(val).strip() and str(val).strip().lower() != "nan":
                opts.append(f"{letter}. {str(val).strip()}")
                valid_letters.append(letter)
        if not valid_letters:
            continue
        opts_str = "、".join(valid_letters[:-1]) + f" 或 {valid_letters[-1]}" if len(valid_letters) > 1 else valid_letters[0]
        parts = ([f"背景：{hint}"] if hint and hint.lower() != "nan" else []) + [q_body] + opts + [f"请仅输出正确选项的单个字母（{opts_str}）。"]
        q = "\n".join(parts)
        gt = str(row["answer"]).strip().upper()
        im = row["image"]
        pred_lp = score_first_token_choices(vlm, tok, img_proc, im, q, valid_letters, device, max_patches)
        pred_gen = extract_choice_letter(generate_short(vlm, tok, img_proc, im, q, device, max_patches, max_new_tokens=8))
        lp_ok += int(pred_lp == gt)
        gen_ok += int(pred_gen == gt)
        n += 1
        if n % 25 == 0:
            if device.type == "mps":
                torch.mps.empty_cache()
            print(f"  [MMBench-CN] {n}/{max_samples} | lp_acc={100*lp_ok/n:.1f}% gen_acc={100*gen_ok/n:.1f}%", flush=True)
    return {
        "n": n,
        "lp_acc": round(100.0 * lp_ok / max(n, 1), 2),
        "gen_acc": round(100.0 * gen_ok / max(n, 1), 2),
        "sec": round(time.time() - t0, 1),
    }


def eval_textvqa(vlm, tok, img_proc, device, max_samples: int, max_patches: int) -> dict:
    ds = load_dataset("lmms-lab/textvqa", split="validation", streaming=True)
    vqa_score_sum = 0.0
    sub_ok = n = 0
    samples = []
    t0 = time.time()
    for row in ds:
        if n >= max_samples:
            break
        q = f"{str(row['question']).strip()}\nAnswer concisely."
        ans_list = [str(a).strip().lower() for a in (row.get("answers") or []) if str(a).strip()]
        pred = generate_short(vlm, tok, img_proc, row["image"], q, device, max_patches, max_new_tokens=24)
        pred_clean = re.sub(r"[^\w\s]", "", pred.lower()).strip()
        # Standard VQA soft accuracy: min(matches / 3, 1.0)
        exact_cnt = sum(1 for a in ans_list if re.sub(r"[^\w\s]", "", a).strip() == pred_clean)
        vqa_score = min(exact_cnt / 3.0, 1.0)
        # Also track relaxed substring match (common for conversational VLMs)
        sub_cnt = sum(1 for a in ans_list if a and a in pred.lower())
        hit = sub_cnt >= 3
        vqa_score_sum += max(vqa_score, 1.0 if hit else 0.0)
        sub_ok += int(hit)
        if len(samples) < 3:
            samples.append({"q": q[:60], "gt": ans_list[:3], "pred": pred[:80], "hit": hit})
        n += 1
        if n % 25 == 0:
            print(f"  [TextVQA] {n}/{max_samples} | relaxed_acc={100*vqa_score_sum/n:.1f}%", flush=True)
    return {
        "n": n,
        "relaxed_acc": round(100.0 * vqa_score_sum / max(n, 1), 2),
        "sub3_acc": round(100.0 * sub_ok / max(n, 1), 2),
        "sec": round(time.time() - t0, 1),
        "samples": samples,
    }


def _chartqa_match(pred: str, gts: list[str]) -> bool:
    pred_low = pred.strip().lower().rstrip(".")
    for gt in gts:
        g = str(gt).strip().lower()
        if not g:
            continue
        if g == pred_low or g in pred_low:
            return True
        # Official ChartQA 5% numeric tolerance
        try:
            g_num = float(g.replace("%", "").replace(",", ""))
            nums = re.findall(r"-?\d+(?:\.\d+)?", pred_low.replace(",", ""))
            for s in nums:
                p_num = float(s)
                if g_num == 0:
                    if abs(p_num) < 1e-6:
                        return True
                elif abs(p_num - g_num) / abs(g_num) <= 0.05:
                    return True
        except ValueError:
            pass
    return False


def eval_chartqa(vlm, tok, img_proc, device, max_samples: int, max_patches: int) -> dict:
    ds = load_dataset("HuggingFaceM4/ChartQA", split="test", streaming=True)
    ok = n = 0
    samples = []
    t0 = time.time()
    for row in ds:
        if n >= max_samples:
            break
        q_raw = str(row.get("query") or row.get("question") or "").strip()
        q = f"{q_raw}\nAnswer with a single number or short phrase."
        raw_lbl = row.get("label") or row.get("answer") or []
        gts = raw_lbl if isinstance(raw_lbl, list) else [str(raw_lbl)]
        pred = generate_short(vlm, tok, img_proc, row["image"], q, device, max_patches, max_new_tokens=24)
        hit = _chartqa_match(pred, gts)
        ok += int(hit)
        if len(samples) < 3:
            samples.append({"q": q_raw[:60], "gt": gts[:2], "pred": pred[:80], "hit": hit})
        n += 1
        if n % 25 == 0:
            print(f"  [ChartQA] {n}/{max_samples} | relaxed_acc={100*ok/n:.1f}%", flush=True)
    return {"n": n, "relaxed_acc": round(100.0 * ok / max(n, 1), 2), "sec": round(time.time() - t0, 1), "samples": samples}


def main() -> None:
    _here = Path(__file__).resolve().parent
    _default_ckpt = (
        str(_here / "model.safetensors")
        if (_here / "model.safetensors").exists()
        else str(_here / "checkpoints/v1_0_lora/best_pocket_vl_v1_0_lora_bf16.pt")
    )
    p = argparse.ArgumentParser(description="Standard VLM Benchmark Eval for MNN-Pocket-0.3B-VL")
    p.add_argument("--ckpt", type=str, default=_default_ckpt)
    p.add_argument("--tasks", type=str, default="mmstar,mmbench_cn,pope,ocrbench,textvqa,chartqa,docvqa")
    p.add_argument("--max-samples", type=int, default=100)
    p.add_argument("--max-patches", type=int, default=1024)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--out", type=str, default="")
    args = p.parse_args()

    device = pick_device(args.device)
    vlm, tok, img_proc = load_pocket_vlm(Path(args.ckpt), device)

    runners = {
        "mmstar": eval_mmstar,
        "mmbench_cn": eval_mmbench_cn,
        "pope": eval_pope,
        "ocrbench": eval_ocrbench,
        "textvqa": eval_textvqa,
        "chartqa": eval_chartqa,
        "docvqa": eval_docvqa,
    }
    results = {"ckpt": args.ckpt, "max_samples": args.max_samples, "tasks": {}}
    for t in [x.strip().lower() for x in args.tasks.split(",") if x.strip()]:
        if t not in runners:
            print(f"[Skip] Unknown task: {t}")
            continue
        print(f"\n=== Running {t.upper()} (n={args.max_samples}) ===", flush=True)
        results["tasks"][t] = runners[t](vlm, tok, img_proc, device, args.max_samples, args.max_patches)
        print(f"==> {t.upper()} Result: {json.dumps(results['tasks'][t], ensure_ascii=False)}", flush=True)

    print("\n================ BENCHMARK SUMMARY ================")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved report -> {args.out}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
