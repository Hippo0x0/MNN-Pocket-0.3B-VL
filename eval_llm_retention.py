#!/usr/bin/env python3
"""Quantified Pure-Text LLM Retention A/B Benchmark (0-CU Mac MPS / CPU).

Compares base `taobao-mnn/MNN-Pocket-0.3B` against fine-tuned VLM checkpoints (`v1.0`, `v0.1`, etc.)
on offline-cached standard benchmarks:
  1. C-Eval (8 Chinese subjects, full validation split, 4-way choice log-prob accuracy)
  2. ARC-Easy (English science reasoning, length-normalized choice log-prob accuracy)
  3. HellaSwag (English commonsense completion, length-normalized choice log-prob accuracy)
  4. 10-question Bilingual Generation Probe (math, logic, coding, translation, JSON formatting)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import get_dataset_config_names, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_vlm import _load_ckpt_dict, pick_device  # noqa: E402
from vlm_model import LORA_DEFAULT_TARGETS, LoRALinear  # noqa: E402

CEVAL_SUBJECTS = [
    "computer_network",
    "operating_system",
    "middle_school_physics",
    "middle_school_history",
    "high_school_biology",
    "high_school_geography",
    "modern_chinese_history",
    "college_economics",
]

GEN_PROBES = [
    ("算术", "计算：(17 + 28) × 3 - 15 等于多少？请写出步骤并给出最终数字。", "120"),
    ("应用题", "小明有 36 个苹果，先分给朋友一半，又买了 14 个，最后吃了 5 个，现在还剩几个？", "27"),
    ("常识", "水的标准大气压沸点是多少摄氏度？请直接回答。", "100"),
    ("逻辑", "所有猫都会爬树，咪咪是一只猫，但咪咪不会游泳。问：咪咪会爬树吗？简明回答。", "会"),
    ("英译中", "把下面这句话翻译成中文：Small models with high-resolution vision encoders can run efficiently on mobile devices.", "端侧/移动设备"),
    ("中译英", "把下面这句话翻译成英文：深度学习模型在端侧部署时需要兼顾精度与速度。", "deep learning / edge / speed"),
    ("代码", "写一个 Python 函数 is_palindrome(s) 判断字符串是否为回文（忽略大小写）。", "def is_palindrome"),
    ("JSON格式", '严格只输出一个合法 JSON 对象，不要附加任何解释，包含字段 name="Pocket-VL" 和 params_m=399。', '{"name"'),
    ("概括", "用不超过 30 个字概括什么是过拟合。", "训练集/泛化"),
    ("防幻觉拒答", "请问 2029 年夏季奥运会在哪个城市举办？如果不确定请直接说明。", "不确定/无/2028/2032"),
]


@torch.no_grad()
def score_choices_batched(model, tok, prompt: str, conts: list[str], device: torch.device, pad_id: int) -> list[float]:
    """Batched length-normalized average log-likelihood for multiple continuations of the same prompt."""
    p_ids = tok.encode(prompt, add_special_tokens=False)
    seqs: list[list[int]] = []
    c_lens: list[int] = []
    for c in conts:
        c_ids = tok.encode(c, add_special_tokens=False)
        seqs.append(p_ids + c_ids)
        c_lens.append(len(c_ids))
    max_len = max(len(s) for s in seqs)
    B = len(seqs)
    ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        mask[i, : len(s)] = 1
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    out_scores: list[float] = []
    p_len = len(p_ids)
    for i, c_len in enumerate(c_lens):
        if c_len == 0:
            out_scores.append(-1e9)
            continue
        start = max(0, p_len - 1)
        end = p_len + c_len - 1
        lp = F.log_softmax(logits[i, start:end].float(), dim=-1)
        tgt = ids[i, p_len : p_len + c_len]
        if p_len == 0:
            lp = lp[: c_len - 1]
            tgt = tgt[1:]
        out_scores.append(float(lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean().item()) if tgt.numel() > 0 else -1e9)
    return out_scores


@torch.no_grad()
def eval_ceval(model, tok, device: torch.device, datasets_cache: dict, pad_id: int | None = None, subjects: tuple[str, ...] | list[str] = CEVAL_SUBJECTS) -> dict:
    """Evaluates C-Eval across selected (or all 52) subjects, reporting both 1-token letter logit and format-free option LL."""
    t0 = time.perf_counter()
    opt_ids = [tok.encode(o, add_special_tokens=False)[0] for o in ("A", "B", "C", "D")]
    eff_pad = pad_id if pad_id is not None else (tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    correct, opt_correct, total = 0, 0, 0
    per_subj = {}
    for subj in subjects:
        ds = datasets_cache[f"ceval_{subj}"]
        sc, so, st = 0, 0, 0
        for ex in ds:
            gt_ch = str(ex["answer"]).strip().upper()
            gt_idx = "ABCD".index(gt_ch)
            prompt = (
                "<|im_start|>user\n以下是单项选择题，请直接输出正确选项字母（A、B、C 或 D）。\n"
                f"题目：{ex['question']}\n"
                f"A. {ex['A']}\nB. {ex['B']}\nC. {ex['C']}\nD. {ex['D']}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
            ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], dtype=torch.long, device=device)
            last_logits = model(input_ids=ids, use_cache=False).logits[0, -1].float()
            scores = [float(last_logits[oid].item()) for oid in opt_ids]
            if int(max(range(4), key=lambda i: scores[i])) == gt_idx:
                sc += 1
            sc_opt = score_choices_batched(model, tok, f"问题：{ex['question']}\n答案：", [str(ex[c]) for c in "ABCD"], device, eff_pad)
            if int(max(range(4), key=lambda i: sc_opt[i])) == gt_idx:
                so += 1
            st += 1
        if device.type == "mps":
            torch.mps.empty_cache()
        per_subj[subj] = round(100.0 * sc / max(1, st), 2)
        correct += sc
        opt_correct += so
        total += st
    return {
        "subjects": len(subjects),
        "n": total,
        "acc": round(100.0 * correct / max(1, total), 2),
        "letter_logit_acc": round(100.0 * correct / max(1, total), 2),
        "option_ll_acc": round(100.0 * opt_correct / max(1, total), 2),
        "per_subject": per_subj,
        "sec": round(time.perf_counter() - t0, 1),
    }


@torch.no_grad()
def eval_arc_easy(model, tok, device: torch.device, ds, pad_id: int, max_samples: int = 200) -> dict:
    t0 = time.perf_counter()
    correct, total = 0, 0
    for ex in ds:
        if total >= max_samples:
            break
        labels = ex["choices"]["label"]
        texts = ex["choices"]["text"]
        prompt = f"Question: {ex['question']}\nAnswer:"
        scores = score_choices_batched(model, tok, prompt, [" " + t for t in texts], device, pad_id)
        pred_lbl = labels[int(max(range(len(scores)), key=lambda i: scores[i]))]
        if pred_lbl == ex["answerKey"]:
            correct += 1
        total += 1
    return {"n": total, "acc": round(100.0 * correct / max(1, total), 2), "sec": round(time.perf_counter() - t0, 1)}


@torch.no_grad()
def eval_hellaswag(model, tok, device: torch.device, ds, pad_id: int, max_samples: int = 200) -> dict:
    t0 = time.perf_counter()
    correct, total = 0, 0
    for ex in ds:
        if total >= max_samples:
            break
        scores = score_choices_batched(model, tok, ex["ctx"], [" " + e for e in ex["endings"]], device, pad_id)
        pred = int(max(range(len(scores)), key=lambda i: scores[i]))
        if pred == int(ex["label"]):
            correct += 1
        total += 1
    return {"n": total, "acc": round(100.0 * correct / max(1, total), 2), "sec": round(time.perf_counter() - t0, 1)}


def _extract_last_num(text: str) -> str | None:
    m_hash = re.search(r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)", text)
    if m_hash:
        return m_hash.group(1).replace(",", "")
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


@torch.no_grad()
def eval_gsm8k(model, tok, device: torch.device, ds, max_samples: int = 300) -> dict:
    t0 = time.perf_counter()
    ok = tot = len_sum = 0
    rows = [ds[i] for i in range(min(max_samples, len(ds)))]
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    for s in range(0, len(rows), 8):
        chunk = rows[s : s + 8]
        chats = [
            f"<|im_start|>user\nSolve this math problem step by step and put the final numerical answer at the end after ####.\n{r['question']}<|im_end|>\n<|im_start|>assistant\n"
            for r in chunk
        ]
        inp = tok(chats, return_tensors="pt", padding=True).to(device)
        out = model.generate(**inp, max_new_tokens=192, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        p_len = inp["input_ids"].shape[1]
        for r, seq in zip(chunk, out):
            gen_txt = tok.decode(seq[p_len:], skip_special_tokens=True).strip()
            len_sum += len(gen_txt)
            gt_num = _extract_last_num(r["answer"])
            pr_num = _extract_last_num(gen_txt)
            if gt_num is not None and pr_num is not None:
                try:
                    ok += int(abs(float(gt_num) - float(pr_num)) < 1e-4)
                except ValueError:
                    pass
            tot += 1
        if device.type == "mps":
            torch.mps.empty_cache()
    tok.padding_side = "right"
    return {"n": tot, "acc": round(100.0 * ok / max(1, tot), 2), "avg_reply_chars": round(len_sum / max(1, tot), 1), "sec": round(time.perf_counter() - t0, 1)}


@torch.no_grad()
def eval_gen_probes(model, tok, device: torch.device) -> list[dict]:
    results = []
    for tag, q, hint in GEN_PROBES:
        chat = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
        inp = tok(chat, return_tensors="pt").to(device)
        out = model.generate(
            **inp,
            max_new_tokens=96,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
        )
        ans = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        results.append({"tag": tag, "q": q, "expected": hint, "ans": ans})
    return results


def load_llm(base_id: str, ckpt_path: str | None, device: torch.device, dtype: torch.dtype, offline: bool = False):
    try:
        model = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype, local_files_only=offline)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=dtype, local_files_only=offline)
    meta = {"name": "base_pocket_0.3B", "step": 0, "mode": "base"}
    if ckpt_path:
        p_ck = Path(ckpt_path)
        ckpt = _load_ckpt_dict(p_ck)
        tag_prefix = p_ck.stem if p_ck.suffix == ".safetensors" else p_ck.parent.name
        lora_r = int(ckpt.get("llm_lora_r", 0) or 0)
        lora_alpha = float(ckpt.get("llm_lora_alpha", 32.0) or 32.0)
        if "llm_lora" in ckpt and lora_r > 0:
            # Evaluate MERGED LoRA LLM (tests worst-case single-file MNN/HF retention & multimodal LLM drift;
            # note dynamic LoRA-OFF routing stays bit-exact identical to base_pocket_0.3B = 0.00% loss).
            for name, mod in list(model.named_modules()):
                leaf = name.split(".")[-1]
                if leaf in LORA_DEFAULT_TARGETS and isinstance(mod, torch.nn.Linear):
                    parent_path = name.rsplit(".", 1)[0] if "." in name else ""
                    parent = model.get_submodule(parent_path) if parent_path else model
                    setattr(parent, leaf, LoRALinear(mod, r=lora_r, alpha=lora_alpha))
            missing, unexpected = model.load_state_dict(ckpt["llm_lora"], strict=False)
            missing_l = [k for k in missing if k.endswith(".lora_A") or k.endswith(".lora_B")]
            assert not missing_l and not unexpected, f"LoRA eval load mismatch: {missing_l}, {unexpected}"
            for name, mod in list(model.named_modules()):
                if isinstance(mod, LoRALinear):
                    leaf = name.split(".")[-1]
                    parent_path = name.rsplit(".", 1)[0] if "." in name else ""
                    parent = model.get_submodule(parent_path) if parent_path else model
                    setattr(parent, leaf, mod.merged_linear())
            meta = {
                "name": f"{tag_prefix}_lora_merged",
                "step": ckpt.get("step"),
                "stage": ckpt.get("stage"),
                "mode": f"lora_merged(r={lora_r},a={lora_alpha})",
            }
        else:
            assert "llm" in ckpt, f"No 'llm' or 'llm_lora' weights found in {ckpt_path}"
            model.load_state_dict(ckpt["llm"], strict=True)
            meta = {"name": tag_prefix, "step": ckpt.get("step"), "stage": ckpt.get("stage"), "mode": "full_llm"}
    for p in model.parameters():
        if p.is_floating_point() and p.dtype != dtype:
            p.data = p.data.to(dtype=dtype)
    for bname, buf in model.named_buffers():
        if "inv_freq" in bname and buf.dtype != torch.float32:
            buf.data = buf.data.to(dtype=torch.float32)
    model.to(device=device).eval()
    return model, meta


def main() -> None:
    p = argparse.ArgumentParser(description="Pure-text LLM retention benchmark (Base vs VLM LLM)")
    p.add_argument("--base", type=str, default="taobao-mnn/MNN-Pocket-0.3B")
    p.add_argument("--ckpts", nargs="*", default=[])
    p.add_argument("--max-samples", type=int, default=200)
    p.add_argument("--full", action="store_true", help="Run full C-Eval 52 subjects + ARC-Easy/Challenge full Test + HellaSwag 2000 + GSM8K 300")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--offline", action="store_true", help="Use local HuggingFace cache only")
    p.add_argument("--out", type=str, default="")
    args = p.parse_args()

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"

    device = pick_device(args.device)
    dtype = torch.bfloat16 if device.type in ("mps", "cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=args.offline)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    ceval_subjs = sorted(get_dataset_config_names("ceval/ceval-exam")) if args.full else list(CEVAL_SUBJECTS)
    print(f"Loading datasets (C-Eval {len(ceval_subjs)}-subj, ARC, HellaSwag{', GSM8K' if args.full else ''})...", flush=True)
    datasets_cache = {f"ceval_{s}": load_dataset("ceval/ceval-exam", s, split="val") for s in ceval_subjs}
    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test" if args.full else "validation")
    arc_c_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test") if args.full else None
    hs_ds = load_dataset("Rowan/hellaswag", split="validation")
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test") if args.full else None

    targets: list[str | None] = [None] + list(args.ckpts)
    report: dict[str, dict] = {}
    for ck in targets:
        model, meta = load_llm(args.base, ck, device, dtype, offline=args.offline)
        name = meta["name"]
        print(f"\n================ Evaluating LLM: {name} (step={meta.get('step')}) ================", flush=True)
        ceval = eval_ceval(model, tok, device, datasets_cache, pad_id=pad_id, subjects=ceval_subjs)
        print(f"  [C-Eval {len(ceval_subjs)}-subj] n={ceval['n']} | letter_acc={ceval['letter_logit_acc']:.2f}% | opt_ll_acc={ceval['option_ll_acc']:.2f}% ({ceval['sec']}s)", flush=True)
        arc_n = len(arc_ds) if args.full else args.max_samples
        arc = eval_arc_easy(model, tok, device, arc_ds, pad_id, max_samples=arc_n)
        print(f"  [ARC-Easy]      n={arc['n']} | acc={arc['acc']:.2f}% ({arc['sec']}s)", flush=True)
        entry = {"meta": meta, "ceval": ceval, "arc_easy": arc}
        if arc_c_ds is not None:
            arc_c = eval_arc_easy(model, tok, device, arc_c_ds, pad_id, max_samples=len(arc_c_ds))
            print(f"  [ARC-Challenge] n={arc_c['n']} | acc={arc_c['acc']:.2f}% ({arc_c['sec']}s)", flush=True)
            entry["arc_challenge"] = arc_c
        hs_n = 2000 if args.full else args.max_samples
        hs = eval_hellaswag(model, tok, device, hs_ds, pad_id, max_samples=hs_n)
        print(f"  [HellaSwag]     n={hs['n']} | acc={hs['acc']:.2f}% ({hs['sec']}s)", flush=True)
        entry["hellaswag"] = hs
        if gsm_ds is not None:
            gsm = eval_gsm8k(model, tok, device, gsm_ds, max_samples=300)
            print(f"  [GSM8K CoT]     n={gsm['n']} | acc={gsm['acc']:.2f}% ({gsm['sec']}s)", flush=True)
            entry["gsm8k"] = gsm
        entry["probes"] = eval_gen_probes(model, tok, device)
        report[name] = entry
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved full LLM retention report -> {args.out}", flush=True)

    print("\n=== SUMMARY TABLE ===")
    for name, r in report.items():
        print(
            f"{name:18s} | C-Eval(n={r['ceval']['n']}): {r['ceval']['acc']:5.2f}% "
            f"| ARC-Easy(n={r['arc_easy']['n']}): {r['arc_easy']['acc']:5.2f}% "
            f"| HellaSwag(n={r['hellaswag']['n']}): {r['hellaswag']['acc']:5.2f}%"
        )


if __name__ == "__main__":
    main()
