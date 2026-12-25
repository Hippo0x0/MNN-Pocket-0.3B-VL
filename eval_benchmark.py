#!/usr/bin/env python3
"""Official-Metric VLM Benchmark Evaluator (v2) for MNN-Pocket-0.3B-VL.

Fixes all 7 evaluation & methodology issues to align with VLMEvalKit / lmms-eval:
  1. ChartQA   : Strict single-number @5% relative tolerance (with % unit handling) or normalized exact text match (NO number-substring matching or multi-guess credit).
  2. TextVQA   : Official EvalAI VQA punctuation/digit/article normalization (preserving decimals like 1.2 != 12) + 10-annotator leave-one-out VQA Soft Accuracy (0/0.3/0.6/0.9/1.0), reported separately from substring diagnostics.
  3. DocVQA    : Official ICDAR ANLS (Average Normalized Levenshtein Similarity, threshold 0.5).
  4. MCQ Parse : Unicode-safe bilingual choice extractor (`"答案是B" -> "B"`, `"Cannot determine" -> ""`, `"A or B" -> ""`).
  5. Sampling  : Deterministic seed-fixed stratified / uniform index selection (`--max-samples 0` runs 100% full split); POPE evaluates all 3 splits (`random`, `popular`, `adversarial`) with both LP & Gen metrics.
  6. Fair IDs  : Identical deterministic `question_id` sets across model versions (`v0.1` vs `v1.0` vs ablations).
  7. Decoupled : Dumps complete per-item predictions to `<out>.predictions.jsonl` and supports zero-GPU instant offline rescoring via `--rescore-jsonl`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "45")

import torch
import torch.nn.functional as F
from datasets import Dataset, load_dataset as _hf_load_dataset
from huggingface_hub import HfApi, hf_hub_download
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


def load_eval_split_cached(repo_id: str, parquet_prefix: str) -> Dataset:
    """Download ONLY the target eval-split Parquet shard(s) to HF cache and return random-access Dataset."""
    api = HfApi()
    last_err = None
    files: list[str] = []
    for attempt in range(5):
        try:
            files = sorted(
                f for f in api.list_repo_files(repo_id, repo_type="dataset")
                if f.endswith(".parquet") and f.startswith(parquet_prefix)
            )
            break
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    if not files:
        raise RuntimeError(f"No parquet files matching {parquet_prefix!r} in {repo_id}: {last_err}")

    local_paths: list[str] = []
    for fn in files:
        for attempt in range(5):
            try:
                local_paths.append(hf_hub_download(repo_id, fn, repo_type="dataset"))
                break
            except Exception as e:
                last_err = e
                time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"Failed downloading {repo_id}/{fn}: {last_err}")
    return Dataset.from_parquet(local_paths)


# ==============================================================================
# 1. Official Pure-Python Scoring Functions (Decoupled & Offline-Rescorable)
# ==============================================================================

def extract_choice_letter(text: str, valid_letters: Iterable[str] = ("A", "B", "C", "D")) -> str:
    """Unicode-safe bilingual MCQ choice extractor (fixes Chinese `答案是B` & rejects `Cannot determine` / `A or B`)."""
    if not text:
        return ""
    valid = "".join(ch.upper() for ch in valid_letters if ch)
    if not valid:
        return ""
    s = text.strip()
    su = s.upper()

    # Guard 0: Reject explicit multi-option hedging ("A or B", "A和B", "A、B", "A/B")
    hedge = re.search(rf"(?<![A-Za-z])([{valid}])\s*(?:OR|AND|或|和|与|、|/)\s*([{valid}])(?![A-Za-z])", su)
    if hedge and hedge.group(1) != hedge.group(2):
        return ""

    # Rule 1: Pure single letter (optionally wrapped in brackets/punctuation)
    m = re.match(rf"^[\s(\[（<\"'`]*([{valid}])[\s)\]）>\"'`.。，,:：!！]*$", su)
    if m:
        return m.group(1)

    # Rule 2: Explicit Chinese / English answer cue ("答案是B", "选 C", "Answer: B", "Option (D)")
    m = re.search(
        rf"(?:正确答案|正确选项|答案|选项|故选|应选|选择|选|ANSWER|OPTION|CHOICE)"
        rf"\s*(?:是|为|IS|:|：)?\s*[\s(\[（<\"'`]*([{valid}])(?![A-Za-z])",
        su,
    )
    if m:
        return m.group(1)

    m = re.search(rf"(?<![A-Za-z])([{valid}])[\s)\]）\"'`]*(?:是正确的|为正确答案|正确|IS\s+CORRECT)", su)
    if m:
        return m.group(1)

    # Rule 3: Leading option marker with explicit delimiter ("B. xxx", "(B) xxx", "B、xxx")
    m = re.match(rf"^\s*(?:[(\[（]\s*([{valid}])\s*[)\]）]|([{valid}])\s*[.、:：)\]])", su)
    if m:
        return m.group(1) or m.group(2)

    # Rule 4: Unambiguous standalone ASCII letter (excluding English indefinite article "A <lowercase_word>")
    s_no_article = re.sub(r"(?<![A-Za-z])A\s+[a-z]{2,}\b", " ", s)
    cands = re.findall(rf"(?<![A-Za-z])([{valid}])(?![A-Za-z])", s_no_article.upper())
    uniq = set(cands)
    if len(uniq) == 1:
        return next(iter(uniq))
    return ""


def extract_yes_no(text: str) -> str:
    """Bilingual Yes/No extractor for generative POPE evaluation."""
    if not text:
        return ""
    s = text.strip().lower()
    has_yes = bool(re.search(r"(?<![a-z])yes(?![a-z])|^是(?:的|。|$)", s))
    has_no = bool(re.search(r"(?<![a-z])(?:no|not)(?![a-z])|^不(?:是|存在)?|^没有", s))
    if has_yes and not has_no:
        return "yes"
    if has_no and not has_yes:
        return "no"
    return ""


def _norm_exact_text(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"^(?:the\s+answer\s+is|answer\s*:)\s*", "", s).strip()
    s = s.strip(" \t\n\r.。,，\"'`")
    s = re.sub(r"\s+", " ", s)
    return s


_SINGLE_NUM_RE = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")


def _parse_single_number(s: str) -> tuple[Optional[float], bool]:
    """Parse string iff it represents a SINGLE unambiguous numeric value; returns (value, has_percent)."""
    s_clean = _norm_exact_text(s)
    if not s_clean:
        return None, False
    # Reject explicit multi-value expressions ("11.9 or 80", "10 to 20")
    matches = _SINGLE_NUM_RE.findall(s_clean)
    if len(matches) != 1:
        return None, False
    tok = matches[0]
    has_pct = tok.endswith("%") or ("percent" in s_clean)
    try:
        val = float(tok.rstrip("%").replace(",", ""))
        return (val if math.isfinite(val) else None), has_pct
    except ValueError:
        return None, False


def _is_year_question_and_gt(question: str, g_raw: str, g_val: Optional[float]) -> bool:
    if g_val is None or not re.fullmatch(r"(?:18|19|20)\d{2}", g_raw.strip()):
        return False
    ql = (question or "").lower()
    return any(k in ql for k in ("which year", "what year", "in what year", "when "))


def score_chartqa(pred: str, gts: list[str], max_rel_change: float = 0.05, question: str = "", year_exact: bool = False) -> float:
    """Official ChartQA Relaxed Accuracy (@5% numeric tolerance, with optional strict year_exact guard)."""
    p_val, p_pct = _parse_single_number(pred)
    p_txt = _norm_exact_text(pred)

    for gt in gts:
        g_raw = str(gt).strip()
        if not g_raw:
            continue
        g_val, g_pct = _parse_single_number(g_raw)
        if g_val is not None:
            if p_val is None:
                continue
            tol = 0.0 if (year_exact and _is_year_question_and_gt(question, g_raw, g_val)) else max_rel_change
            cand_p_vals = [p_val]
            if g_pct and not p_pct and 0.0 < abs(p_val) <= 1.0 < abs(g_val):
                cand_p_vals.append(p_val * 100.0)
            elif p_pct and not g_pct and 0.0 < abs(g_val) <= 1.0 < abs(p_val):
                cand_p_vals.append(p_val / 100.0)
            for pv in cand_p_vals:
                if g_val == 0.0:
                    if abs(pv) < 1e-9:
                        return 1.0
                elif abs(pv - g_val) / abs(g_val) <= tol + 1e-9:
                    return 1.0
        else:
            if p_txt == _norm_exact_text(g_raw):
                return 1.0
    return 0.0


_VQA_NUMBER_MAP = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
_VQA_ARTICLES = {"a", "an", "the"}
_VQA_CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've",
    "couldnt": "couldn't", "didnt": "didn't", "doesnt": "doesn't", "dont": "don't",
    "hadnt": "hadn't", "hasnt": "hasn't", "havent": "haven't", "hed": "he'd",
    "hes": "he's", "im": "i'm", "isnt": "isn't", "itll": "it'll", "lets": "let's",
    "mightnt": "mightn't", "mustnt": "mustn't", "shant": "shan't", "shed": "she'd",
    "shes": "she's", "shouldve": "should've", "shouldnt": "shouldn't", "thatll": "that'll",
    "thats": "that's", "theres": "there's", "theyd": "they'd", "theyll": "they'll",
    "theyre": "they're", "theyve": "they've", "wasnt": "wasn't", "wed": "we'd",
    "well": "we'll", "were": "we're", "weve": "we've", "werent": "weren't",
    "whatll": "what'll", "whats": "what's", "wheres": "where's", "whod": "who'd",
    "wholl": "who'll", "whos": "who's", "wont": "won't", "wouldve": "would've",
    "wouldnt": "wouldn't", "yall": "y'all", "youd": "you'd", "youll": "you'll",
    "youre": "you're", "youve": "you've",
}
_VQA_PUNCT = [
    ";", r"/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-",
    ">", "<", "@", "`", ",", "?", "!",
]


def vqa_clean_answer(s: str) -> str:
    """Official EvalAI VQA v2 / TextVQA answer normalizer (preserves decimal points like 1.2)."""
    s = s.replace("\n", " ").replace("\t", " ").strip().lower()
    # Merge comma-separated digits: 1,000 -> 1000
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    # Remove period ONLY when NOT between two digits (keeps 1.2 intact!)
    s = re.sub(r"(?<!\d)\.|(?<=\d)\.(?!\d)", " ", s)
    # Remove colon when not between digits
    s = re.sub(r"(?<!\d):|(?<=\d):(?!\d)", " ", s)
    for p in _VQA_PUNCT:
        s = s.replace(p, " ")
    # Remove apostrophes except official VQA contractions (e.g. "sheppy's" -> "sheppys", "don't" -> "don't")
    words = []
    for w in s.split():
        w_clean = w if w in _VQA_CONTRACTIONS.values() else w.replace("'", "")
        w_mapped = _VQA_CONTRACTIONS.get(w_clean, w_clean)
        w_mapped = _VQA_NUMBER_MAP.get(w_mapped, w_mapped)
        if w_mapped and w_mapped not in _VQA_ARTICLES:
            words.append(w_mapped)
    return " ".join(words)


def score_textvqa(pred: str, ans_list: list[str]) -> tuple[float, float]:
    """Official 10-annotator leave-one-out VQA Soft Accuracy + separate word-boundary relaxed diagnostic."""
    clean_gts = [vqa_clean_answer(str(a)) for a in ans_list if str(a).strip()]
    if not clean_gts:
        return 0.0, 0.0
    clean_p = vqa_clean_answer(pred)

    if len(clean_gts) == 1:
        vqa_acc = 1.0 if clean_p == clean_gts[0] else 0.0
    else:
        acc_list = []
        for i in range(len(clean_gts)):
            other_matches = sum(1 for j, g in enumerate(clean_gts) if j != i and g == clean_p)
            acc_list.append(min(1.0, other_matches / 3.0))
        vqa_acc = sum(acc_list) / len(acc_list)

    # Separate diagnostic: token-boundary containment (never mixed into official vqa_acc, prevents '12' matching '120')
    wb_hits = sum(
        1 for g in clean_gts
        if g and re.search(rf"(?<![A-Za-z0-9.]){re.escape(g)}(?![A-Za-z0-9.])", clean_p)
    )
    diag_contained = 1.0 if wb_hits >= 3 else 0.0
    return round(vqa_acc, 6), diag_contained


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = curr
    return prev[-1]


def score_docvqa_anls(pred: str, ans_list: list[str], threshold: float = 0.5, strip_sentence_period: bool = True) -> float:
    """Official ICDAR DocVQA ANLS (tau=0.5; strips conversational trailing '.' iff no GT ends with '.')."""
    p = " ".join(pred.strip().lower().split())
    clean_gts = [" ".join(str(gt).strip().lower().split()) for gt in ans_list]
    if strip_sentence_period and p.endswith(".") and not any(g.endswith(".") for g in clean_gts if g):
        p = p[:-1].strip()
    best = 0.0
    for g in clean_gts:
        if not g and not p:
            return 1.0
        denom = max(len(g), len(p))
        if denom == 0:
            continue
        nl = levenshtein_distance(g, p) / denom
        sim = (1.0 - nl) if nl < threshold else 0.0
        if sim > best:
            best = sim
    return round(best, 6)


def score_ocrbench_official(pred: str, ans_list: list[str], dataset_name: str = "", question_type: str = "") -> float:
    """Official Yuliang-Liu/MultimodalOCR OCRBench evaluation rule (HME100k whitespace-stripped case-sensitive)."""
    is_hmer = (dataset_name == "HME100k") or ("Mathematical Expression" in question_type)
    if is_hmer:
        p_clean = pred.strip().replace(" ", "").replace("\n", "")
        for a in ans_list:
            g_clean = str(a).strip().replace(" ", "").replace("\n", "")
            if g_clean and g_clean in p_clean:
                return 1.0
        return 0.0
    p_clean = pred.lower().strip().replace("\n", " ")
    for a in ans_list:
        g_clean = str(a).lower().strip().replace("\n", " ")
        if g_clean and g_clean in p_clean:
            return 1.0
    return 0.0


# ==============================================================================
# 2. Deterministic Sampling, Per-Item JSONL Persistence & Offline Rescoring
# ==============================================================================

KNOWN_SPLIT_SIZES = {
    "mmstar": 1500,
    "mmbench_cn": 4329,
    "pope_sub": 3000,
    "ocrbench": 1000,
    "textvqa": 5000,
    "chartqa": 2500,
    "docvqa": 5349,
}


def select_deterministic_indices(total_n: int, max_samples: int, sampling: str = "stratified", seed: int = 42) -> Optional[set[int]]:
    """Return None for full split (max_samples <= 0 or >= total_n), else deterministic index set covering full split."""
    if max_samples <= 0 or max_samples >= total_n:
        return None
    if sampling == "head":
        return set(range(max_samples))
    # Uniformly divide [0, total_n) into max_samples strata and pick 1 deterministic index per stratum
    rng = random.Random(seed)
    chosen: set[int] = set()
    for k in range(max_samples):
        lo = int(k * total_n / max_samples)
        hi = max(lo + 1, int((k + 1) * total_n / max_samples))
        chosen.add(rng.randrange(lo, hi))
    return chosen


def _write_pred_record(fp, rec: dict) -> None:
    if fp is not None:
        fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fp.flush()


def _compute_binary_prf(tp: int, fp: int, tn: int, fn: int, total_n: Optional[int] = None) -> dict:
    n = total_n if (total_n is not None and total_n > 0) else (tp + fp + tn + fn)
    acc = 100.0 * (tp + tn) / max(n, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 100.0 * 2 * prec * rec / max(prec + rec, 1e-9)
    return {
        "n": n,
        "acc": round(acc, 2),
        "f1": round(f1, 2),
        "yes_rate": round(100.0 * (tp + fp) / max(n, 1), 2),
    }


def rescore_predictions_jsonl(jsonl_path: Path) -> dict:
    """Zero-GPU offline rescorer: recomputes all official task metrics from a saved .predictions.jsonl file."""
    by_task: dict[str, list[dict]] = defaultdict(list)
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                by_task[rec["task"]].append(rec)

    summary: dict[str, dict] = {}
    for task, rows in by_task.items():
        n = len(rows)
        if task in ("mmstar", "mmbench_cn"):
            lp_ok = sum(int(r.get("lp_prediction", "") == r["ground_truth"][0]) for r in rows)
            gen_ok = sum(
                int(extract_choice_letter(r["prediction"], r.get("valid_letters", ["A", "B", "C", "D"])) == r["ground_truth"][0])
                for r in rows
            )
            entry = {"n": n, "lp_acc": round(100.0 * lp_ok / n, 2), "gen_acc": round(100.0 * gen_ok / n, 2)}
            if task == "mmbench_cn" and any("circular_group_id" in r for r in rows):
                grp_gen: dict[str, list[int]] = defaultdict(list)
                grp_lp: dict[str, list[int]] = defaultdict(list)
                for r in rows:
                    gid = str(r.get("circular_group_id", r.get("sample_idx")))
                    g_hit = int(extract_choice_letter(r["prediction"], r.get("valid_letters", ["A", "B", "C", "D"])) == r["ground_truth"][0])
                    l_hit = int(r.get("lp_prediction", "") == r["ground_truth"][0])
                    grp_gen[gid].append(g_hit)
                    grp_lp[gid].append(l_hit)
                entry["circular_groups"] = len(grp_gen)
                entry["circular_gen_acc"] = round(100.0 * sum(1 for v in grp_gen.values() if all(v)) / len(grp_gen), 2)
                entry["circular_lp_acc"] = round(100.0 * sum(1 for v in grp_lp.values() if all(v)) / len(grp_lp), 2)
            summary[task] = entry
        elif task == "pope":
            splits: dict[str, list[dict]] = defaultdict(list)
            for r in rows:
                splits[r.get("category", "all")].append(r)
            sp_out = {}
            for sp, srows in splits.items():
                tp = fp = tn = fn = g_tp = g_fp = g_tn = g_fn = 0
                for r in srows:
                    gt = r["ground_truth"][0].lower()
                    plp = r.get("lp_prediction", "").lower()
                    pgen = extract_yes_no(r["prediction"])
                    tp += int(gt == "yes" and plp == "yes")
                    fp += int(gt == "no" and plp == "yes")
                    tn += int(gt == "no" and plp == "no")
                    fn += int(gt == "yes" and plp != "yes")
                    g_tp += int(gt == "yes" and pgen == "yes")
                    g_fp += int(gt == "no" and pgen == "yes")
                    g_tn += int(gt == "no" and pgen == "no")
                    g_fn += int(gt == "yes" and pgen != "yes")
                sp_out[sp] = {"lp": _compute_binary_prf(tp, fp, tn, fn, len(srows)), "gen": _compute_binary_prf(g_tp, g_fp, g_tn, g_fn, len(srows))}
            summary[task] = {
                "n": n,
                "macro_lp_acc": round(sum(v["lp"]["acc"] for v in sp_out.values()) / len(sp_out), 2),
                "macro_lp_f1": round(sum(v["lp"]["f1"] for v in sp_out.values()) / len(sp_out), 2),
                "macro_gen_acc": round(sum(v["gen"]["acc"] for v in sp_out.values()) / len(sp_out), 2),
                "macro_gen_f1": round(sum(v["gen"]["f1"] for v in sp_out.values()) / len(sp_out), 2),
                "by_split": sp_out,
            }
        elif task == "ocrbench":
            sc = [score_ocrbench_official(r["prediction"], r["ground_truth"], r.get("dataset", ""), r.get("category", "")) for r in rows]
            summary[task] = {"n": n, "acc": round(100.0 * sum(sc) / n, 2), "points": int(round(sum(sc)))}
        elif task == "textvqa":
            pairs = [score_textvqa(r["prediction"], r["ground_truth"]) for r in rows]
            summary[task] = {
                "n": n,
                "vqa_acc": round(100.0 * sum(x[0] for x in pairs) / n, 2),
                "diag_word_contained_acc": round(100.0 * sum(x[1] for x in pairs) / n, 2),
            }
        elif task == "chartqa":
            sc = [score_chartqa(r["prediction"], r["ground_truth"], question=r.get("question", ""), year_exact=False) for r in rows]
            sc_yr = [score_chartqa(r["prediction"], r["ground_truth"], question=r.get("question", ""), year_exact=True) for r in rows]
            summary[task] = {
                "n": n,
                "relaxed_acc": round(100.0 * sum(sc) / n, 2),
                "year_exact_relaxed_acc": round(100.0 * sum(sc_yr) / n, 2),
            }
        elif task == "docvqa":
            sc = [score_docvqa_anls(r["prediction"], r["ground_truth"], strip_sentence_period=True) for r in rows]
            sc_raw = [score_docvqa_anls(r["prediction"], r["ground_truth"], strip_sentence_period=False) for r in rows]
            summary[task] = {
                "n": n,
                "anls": round(100.0 * sum(sc) / n, 2),
                "anls_raw_punct": round(100.0 * sum(sc_raw) / n, 2),
            }
        elif task == "infovqa":
            sc = [score_docvqa_anls(r["prediction"], r["ground_truth"], strip_sentence_period=True) for r in rows]
            sc_raw = [score_docvqa_anls(r["prediction"], r["ground_truth"], strip_sentence_period=False) for r in rows]
            summary[task] = {
                "n": n,
                "anls": round(100.0 * sum(sc) / n, 2),
                "anls_raw_punct": round(100.0 * sum(sc_raw) / n, 2),
            }
        elif task == "ai2d":
            gen_ok = sum(int(extract_choice_letter(r["prediction"], tuple(r.get("valid_letters") or ("A", "B", "C", "D"))) == r["ground_truth"][0]) for r in rows)
            lp_ok = sum(int(r.get("lp_prediction") == r["ground_truth"][0]) for r in rows)
            summary[task] = {"n": n, "lp_acc": round(100.0 * lp_ok / n, 2), "gen_acc": round(100.0 * gen_ok / n, 2)}
    return summary


# ==============================================================================
# 3. Multimodal Model Inference Runners
# ==============================================================================

def _lazy_chat_imports():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from chat_vlm import encode_single_image_embeds, load_pocket_vlm, pick_device
    return encode_single_image_embeds, load_pocket_vlm, pick_device


def _ensure_pil_rgb(im) -> Image.Image:
    if isinstance(im, Image.Image):
        return im.convert("RGB")
    if isinstance(im, (bytes, bytearray)):
        import io
        return Image.open(io.BytesIO(im)).convert("RGB")
    if isinstance(im, dict):
        import io
        if im.get("bytes"):
            return Image.open(io.BytesIO(im["bytes"])).convert("RGB")
        if im.get("path"):
            return Image.open(im["path"]).convert("RGB")
    raise TypeError(f"Unsupported image payload type: {type(im)}")


def _build_inputs_embeds(vlm, tok, img_proc, image: Image.Image, prompt: str, device: torch.device, max_patches: int):
    encode_single_image_embeds, _, _ = _lazy_chat_imports()
    pil_im = _ensure_pil_rgb(image)
    chat = f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n<|im_start|>assistant\n"
    input_ids = torch.tensor([tok.encode(chat, add_special_tokens=False)], dtype=torch.long, device=device)
    txt_embeds = vlm.llm.get_input_embeddings()(input_ids)
    is_mps = device.type == "mps"
    for attempt in range(3 if is_mps else 1):
        ve = encode_single_image_embeds(vlm, img_proc, pil_im, device, max_num_patches=max_patches)
        if not is_mps or torch.isfinite(ve).all():
            return torch.cat([ve, txt_embeds], dim=1)
        print(
            f"  [MPSGuard] non-finite visual_embeds detected (vision/projector NaN); flushing MPS cache & re-encoding ({attempt + 1}/2)",
            flush=True,
        )
        torch.mps.empty_cache()
        torch.mps.synchronize()
    return torch.cat([ve, txt_embeds], dim=1)


_MPS_GEN_CALLS = 0


def _mps_safe_generate(
    vlm,
    tok,
    inputs_embeds: torch.Tensor,
    attn_mask: torch.Tensor,
    device: torch.device,
    *,
    max_new_tokens: int,
    max_retries: int = 2,
    rebuild_embeds_fn=None,
) -> str:
    """Run greedy generate() with Apple MPS bf16 sync + token-0 ('!!!!!') glitch retry guard."""
    global _MPS_GEN_CALLS
    is_mps = device.type == "mps"
    gen_txt = ""
    for attempt in range(max_retries + 1):
        if is_mps:
            torch.mps.synchronize()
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
        if is_mps:
            torch.mps.synchronize()
        ids = gen_ids[0].tolist()
        gen_txt = tok.decode(ids, skip_special_tokens=True).strip()
        if not is_mps or (ids.count(0) < 5 and "!!!!!" not in gen_txt):
            break
        if attempt < max_retries:
            finite_ie = bool(torch.isfinite(inputs_embeds).all().item())
            print(
                f"  [MPSGuard] token-0 ('!!!!!') glitch detected (inputs_embeds finite={finite_ie}); flushing MPS cache & retrying ({attempt + 1}/{max_retries})",
                flush=True,
            )
            torch.mps.empty_cache()
            torch.mps.synchronize()
            if rebuild_embeds_fn is not None:
                inputs_embeds = rebuild_embeds_fn()
                attn_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=device)
    if is_mps:
        _MPS_GEN_CALLS += 1
        if _MPS_GEN_CALLS % 25 == 0:
            torch.mps.empty_cache()
    return gen_txt


@torch.no_grad()
def score_and_generate_mcq(
    vlm, tok, img_proc, image: Image.Image, prompt: str, choices: list[str], device, max_patches: int, max_new_tokens: int = 12
) -> tuple[str, str]:
    """Single image-encoding pass returning BOTH first-token choice LP prediction and greedy generated text."""
    if getattr(vlm, "llm_lora_r", 0) > 0:
        vlm.set_lora_enabled(True)
    rebuild = lambda: _build_inputs_embeds(vlm, tok, img_proc, image, prompt, device, max_patches)
    inputs_embeds = rebuild()
    attn_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=device)
    logits = vlm.llm(inputs_embeds=inputs_embeds, attention_mask=attn_mask, use_cache=False).logits[0, -1].float()
    log_probs = F.log_softmax(logits, dim=-1)
    best_c, best_lp = choices[0], -1e9
    for c in choices:
        tid = tok.encode(c, add_special_tokens=False)[0]
        lp = log_probs[tid].item()
        if lp > best_lp:
            best_lp, best_c = lp, c
    gen_txt = _mps_safe_generate(
        vlm, tok, inputs_embeds, attn_mask, device, max_new_tokens=max_new_tokens, rebuild_embeds_fn=rebuild
    )
    return best_c, gen_txt


@torch.no_grad()
def generate_short(vlm, tok, img_proc, image: Image.Image, prompt: str, device, max_patches: int, max_new_tokens: int = 32) -> str:
    if getattr(vlm, "llm_lora_r", 0) > 0:
        vlm.set_lora_enabled(True)
    rebuild = lambda: _build_inputs_embeds(vlm, tok, img_proc, image, prompt, device, max_patches)
    inputs_embeds = rebuild()
    attn_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=device)
    return _mps_safe_generate(
        vlm, tok, inputs_embeds, attn_mask, device, max_new_tokens=max_new_tokens, rebuild_embeds_fn=rebuild
    )


@torch.no_grad()
def score_first_token_choices(vlm, tok, img_proc, image: Image.Image, prompt: str, choices: list[str], device, max_patches: int) -> str:
    if getattr(vlm, "llm_lora_r", 0) > 0:
        vlm.set_lora_enabled(True)
    inputs_embeds = _build_inputs_embeds(vlm, tok, img_proc, image, prompt, device, max_patches)
    attn_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=device)
    logits = vlm.llm(inputs_embeds=inputs_embeds, attention_mask=attn_mask, use_cache=False).logits[0, -1].float()
    log_probs = F.log_softmax(logits, dim=-1)
    best_c, best_lp = choices[0], -1e9
    for c in choices:
        tid = tok.encode(c, add_special_tokens=False)[0]
        lp = log_probs[tid].item()
        if lp > best_lp:
            best_lp, best_c = lp, c
    return best_c


def eval_mmstar(vlm, tok, img_proc, device, max_samples: int, max_patches: int, sampling: str = "stratified", seed: int = 42, pred_fp=None) -> dict:
    ds = load_eval_split_cached("Lin-Chen/MMStar", "mmstar.parquet")
    chosen = select_deterministic_indices(len(ds), max_samples, sampling, seed)
    indices = sorted(chosen) if chosen is not None else list(range(len(ds)))
    lp_ok = gen_ok = n = 0
    by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    t0 = time.time()
    for idx in indices:
        row = ds[idx]
        q = f"{row['question'].strip()}\nAnswer with a single letter (A, B, C, or D)."
        gt = str(row["answer"]).strip().upper()
        cat = str(row.get("category") or "unknown")
        qid = row.get("index", idx)
        pred_lp, raw_gen = score_and_generate_mcq(vlm, tok, img_proc, row["image"], q, ["A", "B", "C", "D"], device, max_patches, max_new_tokens=12)
        pred_gen = extract_choice_letter(raw_gen, ("A", "B", "C", "D"))
        hit_lp = int(pred_lp == gt)
        hit_gen = int(pred_gen == gt)
        lp_ok += hit_lp
        gen_ok += hit_gen
        by_cat[cat][0] += hit_lp
        by_cat[cat][1] += hit_gen
        by_cat[cat][2] += 1
        n += 1
        _write_pred_record(pred_fp, {
            "task": "mmstar", "sample_idx": idx, "question_id": qid, "category": cat,
            "question": q, "prediction": raw_gen, "parsed_choice": pred_gen, "lp_prediction": pred_lp,
            "ground_truth": [gt], "valid_letters": ["A", "B", "C", "D"], "score": hit_gen, "lp_score": hit_lp,
        })
        if n % 25 == 0:
            if device.type == "mps":
                torch.mps.empty_cache()
            print(f"  [MMStar] {n}/{len(indices)} | lp_acc={100*lp_ok/n:.2f}% gen_acc={100*gen_ok/n:.2f}%", flush=True)
    return {
        "n": n,
        "sampling": "full" if chosen is None else sampling,
        "lp_acc": round(100.0 * lp_ok / max(n, 1), 2),
        "gen_acc": round(100.0 * gen_ok / max(n, 1), 2),
        "by_category": {k: {"n": v[2], "lp_acc": round(100.0 * v[0] / v[2], 2), "gen_acc": round(100.0 * v[1] / v[2], 2)} for k, v in by_cat.items() if v[2] > 0},
        "sec": round(time.time() - t0, 1),
    }


def eval_mmbench_cn(vlm, tok, img_proc, device, max_samples: int, max_patches: int, sampling: str = "stratified", seed: int = 42, pred_fp=None) -> dict:
    """Evaluates MMBench-CN reporting BOTH Vanilla Single-Pass Acc AND Official OpenCompass CircularEval Acc."""
    ds = load_eval_split_cached("lmms-lab/MMBench_CN", "data/dev-")
    groups_map: dict[tuple, list[int]] = defaultdict(list)
    row_to_gid: dict[int, int] = {}
    for idx in range(len(ds)):
        r = ds[idx]
        im = r["image"]
        if isinstance(im, dict) and im.get("bytes"):
            im_hash = hashlib.md5(im["bytes"]).hexdigest()[:12]
        elif isinstance(im, (bytes, bytearray)):
            im_hash = hashlib.md5(im).hexdigest()[:12]
        else:
            im_hash = hashlib.md5(_ensure_pil_rgb(im).tobytes()).hexdigest()[:12]
        opts_key = frozenset(
            str(r.get(c)).strip() for c in ("A", "B", "C", "D")
            if r.get(c) is not None and str(r.get(c)).strip() and str(r.get(c)).strip().lower() != "nan"
        )
        key = (im_hash, str(r.get("hint") or "").strip(), str(r["question"]).strip(), opts_key)
        groups_map[key].append(idx)
    group_list = list(groups_map.values())
    for gid, g_rows in enumerate(group_list):
        for r_idx in g_rows:
            row_to_gid[r_idx] = gid

    if max_samples <= 0 or max_samples >= len(ds):
        chosen_gids = list(range(len(group_list)))
    else:
        # Sample complete CircularEval groups (~3.9 rows/group) so CircularEval is always exact!
        target_groups = max(1, round(max_samples / max(1.0, len(ds) / len(group_list))))
        sel = select_deterministic_indices(len(group_list), target_groups, sampling, seed)
        chosen_gids = sorted(sel) if sel is not None else list(range(len(group_list)))

    indices = sorted(r_idx for gid in chosen_gids for r_idx in group_list[gid])
    lp_ok = gen_ok = n = 0
    grp_gen: dict[int, list[int]] = defaultdict(list)
    grp_lp: dict[int, list[int]] = defaultdict(list)
    t0 = time.time()
    for idx in indices:
        row = ds[idx]
        gid = row_to_gid[idx]
        hint = str(row.get("hint") or "").strip()
        q_body = str(row["question"]).strip()
        opts, valid_letters = [], []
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
        cat = str(row.get("category") or "unknown")
        qid = row.get("index", idx)
        pred_lp, raw_gen = score_and_generate_mcq(vlm, tok, img_proc, row["image"], q, valid_letters, device, max_patches, max_new_tokens=12)
        pred_gen = extract_choice_letter(raw_gen, valid_letters)
        hit_lp = int(pred_lp == gt)
        hit_gen = int(pred_gen == gt)
        lp_ok += hit_lp
        gen_ok += hit_gen
        grp_lp[gid].append(hit_lp)
        grp_gen[gid].append(hit_gen)
        n += 1
        _write_pred_record(pred_fp, {
            "task": "mmbench_cn", "sample_idx": idx, "question_id": qid, "circular_group_id": gid, "category": cat,
            "question": q, "prediction": raw_gen, "parsed_choice": pred_gen, "lp_prediction": pred_lp,
            "ground_truth": [gt], "valid_letters": valid_letters, "score": hit_gen, "lp_score": hit_lp,
        })
        if n % 50 == 0:
            if device.type == "mps":
                torch.mps.empty_cache()
            c_acc = 100.0 * sum(1 for v in grp_gen.values() if all(v)) / max(1, len(grp_gen))
            print(f"  [MMBench-CN] {n}/{len(indices)} | vanilla_gen={100*gen_ok/n:.2f}% | circular_gen={c_acc:.2f}%", flush=True)
    n_grp = max(1, len(grp_gen))
    return {
        "n": n,
        "circular_groups": len(grp_gen),
        "sampling": "full" if (max_samples <= 0 or max_samples >= len(ds)) else f"{sampling}_circular_groups",
        "lp_acc": round(100.0 * lp_ok / max(n, 1), 2),
        "gen_acc": round(100.0 * gen_ok / max(n, 1), 2),
        "circular_lp_acc": round(100.0 * sum(1 for v in grp_lp.values() if all(v)) / n_grp, 2),
        "circular_gen_acc": round(100.0 * sum(1 for v in grp_gen.values() if all(v)) / n_grp, 2),
        "sec": round(time.time() - t0, 1),
    }


def eval_pope(vlm, tok, img_proc, device, max_samples: int, max_patches: int, sampling: str = "stratified", seed: int = 42, pred_fp=None) -> dict:
    """Evaluates POPE across all 3 official splits (random, popular, adversarial) with both LP and Gen metrics."""
    per_split_n = 0 if max_samples <= 0 else max(1, math.ceil(max_samples / 3))
    cached_pope: dict[tuple[str, int], dict] = getattr(vlm, "_resume_pope_cache", {})
    by_split = {}
    tot_n = 0
    t0 = time.time()
    for sp in ("random", "popular", "adversarial"):
        ds = load_eval_split_cached("lmms-lab/POPE", f"Full/{sp}-")
        chosen = select_deterministic_indices(len(ds), per_split_n, sampling, seed)
        indices = sorted(chosen) if chosen is not None else list(range(len(ds)))
        tp = fp = tn = fn = g_tp = g_fp = g_tn = g_fn = n = 0
        for idx in indices:
            prev = cached_pope.get((sp, idx))
            if prev is not None:
                gt = prev["ground_truth"][0].lower()
                plp = prev["lp_prediction"].lower()
                pgen = extract_yes_no(prev["prediction"])
            else:
                row = ds[idx]
                q = f"{row['question'].strip()} Answer Yes or No."
                gt = str(row["answer"]).strip().lower()
                qid = row.get("question_id", f"{sp}_{idx}")
                pred_lp_raw, raw_gen = score_and_generate_mcq(vlm, tok, img_proc, row["image"], q, ["Yes", "No"], device, max_patches, max_new_tokens=8)
                plp = pred_lp_raw.lower()
                pgen = extract_yes_no(raw_gen)
                _write_pred_record(pred_fp, {
                    "task": "pope", "sample_idx": idx, "question_id": qid, "category": sp,
                    "question": q, "prediction": raw_gen, "parsed_yes_no": pgen, "lp_prediction": plp,
                    "ground_truth": [gt], "score": int(pgen == gt), "lp_score": int(plp == gt),
                })
            tp += int(gt == "yes" and plp == "yes")
            fp += int(gt == "no" and plp == "yes")
            tn += int(gt == "no" and plp == "no")
            fn += int(gt == "yes" and plp != "yes")
            g_tp += int(gt == "yes" and pgen == "yes")
            g_fp += int(gt == "no" and pgen == "yes")
            g_tn += int(gt == "no" and pgen == "no")
            g_fn += int(gt == "yes" and pgen != "yes")
            n += 1
            tot_n += 1
            if prev is None and n % 50 == 0 and device.type == "mps":
                torch.mps.empty_cache()
        by_split[sp] = {"lp": _compute_binary_prf(tp, fp, tn, fn, n), "gen": _compute_binary_prf(g_tp, g_fp, g_tn, g_fn, n)}
        print(f"  [POPE/{sp}] n={n} | LP acc={by_split[sp]['lp']['acc']}% F1={by_split[sp]['lp']['f1']} | Gen acc={by_split[sp]['gen']['acc']}% F1={by_split[sp]['gen']['f1']}", flush=True)
    return {
        "n": tot_n,
        "sampling": "full" if per_split_n == 0 else sampling,
        "macro_lp_acc": round(sum(v["lp"]["acc"] for v in by_split.values()) / 3.0, 2),
        "macro_lp_f1": round(sum(v["lp"]["f1"] for v in by_split.values()) / 3.0, 2),
        "macro_gen_acc": round(sum(v["gen"]["acc"] for v in by_split.values()) / 3.0, 2),
        "macro_gen_f1": round(sum(v["gen"]["f1"] for v in by_split.values()) / 3.0, 2),
        "by_split": by_split,
        "sec": round(time.time() - t0, 1),
    }


def eval_ocrbench(vlm, tok, img_proc, device, max_samples: int, max_patches: int, sampling: str = "stratified", seed: int = 42, pred_fp=None) -> dict:
    ds = load_eval_split_cached("echo840/OCRBench", "data/test-")
    chosen = select_deterministic_indices(len(ds), max_samples, sampling, seed)
    indices = sorted(chosen) if chosen is not None else list(range(len(ds)))
    ok_sum = 0.0
    n = 0
    by_type: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    t0 = time.time()
    for idx in indices:
        row = ds[idx]
        q = str(row["question"]).strip()
        ds_name = str(row.get("dataset") or "")
        q_type = str(row.get("question_type") or "unknown")
        ans_list = [str(a) for a in (row["answer"] if isinstance(row["answer"], list) else [row["answer"]])]
        max_tok = 96 if ("HME100k" in ds_name or "Key Information" in q_type) else 48
        pred = generate_short(vlm, tok, img_proc, row["image"], q, device, max_patches, max_new_tokens=max_tok)
        sc = score_ocrbench_official(pred, ans_list, ds_name, q_type)
        ok_sum += sc
        by_type[q_type][0] += sc
        by_type[q_type][1] += 1
        n += 1
        _write_pred_record(pred_fp, {
            "task": "ocrbench", "sample_idx": idx, "question_id": idx, "dataset": ds_name, "category": q_type,
            "question": q, "prediction": pred, "ground_truth": ans_list, "score": sc,
        })
        if n % 25 == 0:
            if device.type == "mps":
                torch.mps.empty_cache()
            print(f"  [OCRBench] {n}/{len(indices)} | official_acc={100*ok_sum/n:.2f}%", flush=True)
    return {
        "n": n,
        "sampling": "full" if chosen is None else sampling,
        "acc": round(100.0 * ok_sum / max(n, 1), 2),
        "points": int(round(ok_sum)),
        "by_question_type": {k: {"n": int(v[1]), "acc": round(100.0 * v[0] / v[1], 2)} for k, v in by_type.items() if v[1] > 0},
        "sec": round(time.time() - t0, 1),
    }


def eval_textvqa(vlm, tok, img_proc, device, max_samples: int, max_patches: int, sampling: str = "stratified", seed: int = 42, pred_fp=None) -> dict:
    ds = load_eval_split_cached("lmms-lab/textvqa", "data/validation-")
    chosen = select_deterministic_indices(len(ds), max_samples, sampling, seed)
    indices = sorted(chosen) if chosen is not None else list(range(len(ds)))
    vqa_sum = diag_sum = 0.0
    n = 0
    t0 = time.time()
    for idx in indices:
        row = ds[idx]
        q = f"{str(row['question']).strip()}\nAnswer concisely with a short word, number, or phrase."
        ans_list = [str(a) for a in (row.get("answers") or []) if str(a).strip()]
        qid = row.get("question_id", idx)
        pred = generate_short(vlm, tok, img_proc, row["image"], q, device, max_patches, max_new_tokens=24)
        vqa_sc, diag_sc = score_textvqa(pred, ans_list)
        vqa_sum += vqa_sc
        diag_sum += diag_sc
        n += 1
        _write_pred_record(pred_fp, {
            "task": "textvqa", "sample_idx": idx, "question_id": qid,
            "question": q, "prediction": pred, "ground_truth": ans_list,
            "score": vqa_sc, "diag_word_contained": diag_sc,
        })
        if n % 25 == 0:
            if device.type == "mps":
                torch.mps.empty_cache()
            print(f"  [TextVQA] {n}/{len(indices)} | official_vqa_acc={100*vqa_sum/n:.2f}% (diag_contained={100*diag_sum/n:.2f}%)", flush=True)
    return {
        "n": n,
        "sampling": "full" if chosen is None else sampling,
        "vqa_acc": round(100.0 * vqa_sum / max(n, 1), 2),
        "diag_word_contained_acc": round(100.0 * diag_sum / max(n, 1), 2),
        "sec": round(time.time() - t0, 1),
    }


def eval_chartqa(vlm, tok, img_proc, device, max_samples: int, max_patches: int, sampling: str = "stratified", seed: int = 42, pred_fp=None) -> dict:
    ds = load_eval_split_cached("HuggingFaceM4/ChartQA", "data/test-")
    chosen = select_deterministic_indices(len(ds), max_samples, sampling, seed)
    indices = sorted(chosen) if chosen is not None else list(range(len(ds)))
    ok_sum = yr_sum = 0.0
    by_split: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    n = 0
    t0 = time.time()
    for idx in indices:
        row = ds[idx]
        q_raw = str(row.get("query") or row.get("question") or "").strip()
        q = f"{q_raw}\nAnswer ONLY with the exact number or short entity name, nothing else."
        raw_lbl = row.get("label") or row.get("answer") or []
        gts = [str(x) for x in (raw_lbl if isinstance(raw_lbl, list) else [raw_lbl])]
        hm = "human" if str(row.get("human_or_machine", "")) in ("0", "human") else "augmented"
        pred = generate_short(vlm, tok, img_proc, row["image"], q, device, max_patches, max_new_tokens=24)
        sc = score_chartqa(pred, gts, question=q_raw, year_exact=False)
        sc_yr = score_chartqa(pred, gts, question=q_raw, year_exact=True)
        ok_sum += sc
        yr_sum += sc_yr
        by_split[hm][0] += sc
        by_split[hm][1] += 1
        n += 1
        _write_pred_record(pred_fp, {
            "task": "chartqa", "sample_idx": idx, "question_id": idx, "category": hm,
            "question": q_raw, "prediction": pred, "ground_truth": gts, "score": sc, "year_exact_score": sc_yr,
        })
        if n % 25 == 0:
            if device.type == "mps":
                torch.mps.empty_cache()
            print(f"  [ChartQA] {n}/{len(indices)} | official_relaxed_acc={100*ok_sum/n:.2f}% (year_exact={100*yr_sum/n:.2f}%)", flush=True)
    return {
        "n": n,
        "sampling": "full" if chosen is None else sampling,
        "relaxed_acc": round(100.0 * ok_sum / max(n, 1), 2),
        "year_exact_relaxed_acc": round(100.0 * yr_sum / max(n, 1), 2),
        "by_subset": {k: {"n": int(v[1]), "relaxed_acc": round(100.0 * v[0] / v[1], 2)} for k, v in by_split.items() if v[1] > 0},
        "sec": round(time.time() - t0, 1),
    }


def eval_docvqa(vlm, tok, img_proc, device, max_samples: int, max_patches: int, sampling: str = "stratified", seed: int = 42, pred_fp=None) -> dict:
    ds = load_eval_split_cached("lmms-lab/DocVQA", "DocVQA/validation-")
    chosen = select_deterministic_indices(len(ds), max_samples, sampling, seed)
    indices = sorted(chosen) if chosen is not None else list(range(len(ds)))
    cached_doc: dict[int, dict] = getattr(vlm, "_resume_docvqa_cache", {})
    anls_sum = anls_raw_sum = 0.0
    n = 0
    t0 = time.time()
    for idx in indices:
        prev = cached_doc.get(idx)
        if prev is not None:
            sc = score_docvqa_anls(prev["prediction"], prev["ground_truth"], strip_sentence_period=True)
            sc_raw = score_docvqa_anls(prev["prediction"], prev["ground_truth"], strip_sentence_period=False)
        else:
            row = ds[idx]
            q = f"{row['question'].strip()}\nAnswer ONLY with the exact span from the document."
            ans_list = [str(a) for a in (row.get("answers") or []) if str(a).strip()]
            qid = row.get("questionId", idx)
            pred = generate_short(vlm, tok, img_proc, row["image"], q, device, max_patches, max_new_tokens=32)
            sc = score_docvqa_anls(pred, ans_list, strip_sentence_period=True)
            sc_raw = score_docvqa_anls(pred, ans_list, strip_sentence_period=False)
            _write_pred_record(pred_fp, {
                "task": "docvqa", "sample_idx": idx, "question_id": qid,
                "question": q, "prediction": pred, "ground_truth": ans_list, "score": sc, "score_raw_punct": sc_raw,
            })
        anls_sum += sc
        anls_raw_sum += sc_raw
        n += 1
        if prev is None and n % 25 == 0:
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()
            print(f"  [DocVQA] {n}/{len(indices)} | official_ANLS={100*anls_sum/n:.2f}% (raw_punct={100*anls_raw_sum/n:.2f}%)", flush=True)
    return {
        "n": n,
        "sampling": "full" if chosen is None else sampling,
        "anls": round(100.0 * anls_sum / max(n, 1), 2),
        "anls_raw_punct": round(100.0 * anls_raw_sum / max(n, 1), 2),
        "sec": round(time.time() - t0, 1),
    }


def eval_infovqa(vlm, tok, img_proc, device, max_samples: int, max_patches: int, sampling: str = "stratified", seed: int = 42, pred_fp=None) -> dict:
    """Evaluates InfographicVQA (validation split) using official ANLS metric."""
    ds = load_eval_split_cached("lmms-lab/DocVQA", "InfographicVQA/validation-")
    chosen = select_deterministic_indices(len(ds), max_samples, sampling, seed)
    indices = sorted(chosen) if chosen is not None else list(range(len(ds)))
    anls_sum = anls_raw_sum = 0.0
    n = 0
    t0 = time.time()
    for idx in indices:
        row = ds[idx]
        q = f"{row['question'].strip()}\nAnswer ONLY with the exact span from the infographic."
        ans_list = [str(a) for a in (row.get("answers") or []) if str(a).strip()]
        qid = row.get("questionId", idx)
        pred = generate_short(vlm, tok, img_proc, row["image"], q, device, max_patches, max_new_tokens=32)
        sc = score_docvqa_anls(pred, ans_list, strip_sentence_period=True)
        sc_raw = score_docvqa_anls(pred, ans_list, strip_sentence_period=False)
        anls_sum += sc
        anls_raw_sum += sc_raw
        n += 1
        _write_pred_record(pred_fp, {
            "task": "infovqa", "sample_idx": idx, "question_id": qid,
            "question": q, "prediction": pred, "ground_truth": ans_list, "score": sc, "score_raw_punct": sc_raw,
        })
        if n % 25 == 0:
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()
            print(f"  [InfoVQA] {n}/{len(indices)} | official_ANLS={100*anls_sum/n:.2f}% (raw_punct={100*anls_raw_sum/n:.2f}%)", flush=True)
    return {
        "n": n,
        "sampling": "full" if chosen is None else sampling,
        "anls": round(100.0 * anls_sum / max(n, 1), 2),
        "anls_raw_punct": round(100.0 * anls_raw_sum / max(n, 1), 2),
        "sec": round(time.time() - t0, 1),
    }


def eval_ai2d(vlm, tok, img_proc, device, max_samples: int, max_patches: int, sampling: str = "stratified", seed: int = 42, pred_fp=None) -> dict:
    """Evaluates AI2D (test split) reporting both first-token LP and greedy Gen accuracy."""
    ds = load_eval_split_cached("lmms-lab/ai2d", "data/test-")
    chosen = select_deterministic_indices(len(ds), max_samples, sampling, seed)
    indices = sorted(chosen) if chosen is not None else list(range(len(ds)))
    letters_all = ["A", "B", "C", "D", "E", "F"]
    lp_ok = gen_ok = n = 0
    t0 = time.time()
    for idx in indices:
        row = ds[idx]
        opts = list(row.get("options") or [])
        valid_letters = letters_all[: len(opts)] if opts else ["A", "B", "C", "D"]
        opt_lines = "\n".join(f"{ltr}. {opt}" for ltr, opt in zip(valid_letters, opts))
        q = f"{str(row['question']).strip()}\n{opt_lines}\nAnswer with a single letter ({', '.join(valid_letters)})."
        raw_ans = str(row["answer"]).strip().upper()
        if raw_ans.isdigit() and int(raw_ans) < len(valid_letters):
            gt = valid_letters[int(raw_ans)]
        else:
            gt = raw_ans[:1]
        pred_lp, raw_gen = score_and_generate_mcq(vlm, tok, img_proc, row["image"], q, valid_letters, device, max_patches, max_new_tokens=12)
        pred_gen = extract_choice_letter(raw_gen, tuple(valid_letters))
        hit_lp = int(pred_lp == gt)
        hit_gen = int(pred_gen == gt)
        lp_ok += hit_lp
        gen_ok += hit_gen
        n += 1
        _write_pred_record(pred_fp, {
            "task": "ai2d", "sample_idx": idx, "question_id": idx,
            "question": q, "prediction": raw_gen, "parsed_choice": pred_gen, "lp_prediction": pred_lp,
            "ground_truth": [gt], "valid_letters": valid_letters, "score": hit_gen, "lp_score": hit_lp,
        })
        if n % 25 == 0:
            if device.type == "mps":
                torch.mps.empty_cache()
            print(f"  [AI2D] {n}/{len(indices)} | lp_acc={100*lp_ok/n:.2f}% gen_acc={100*gen_ok/n:.2f}%", flush=True)
    return {
        "n": n,
        "sampling": "full" if chosen is None else sampling,
        "lp_acc": round(100.0 * lp_ok / max(n, 1), 2),
        "gen_acc": round(100.0 * gen_ok / max(n, 1), 2),
        "sec": round(time.time() - t0, 1),
    }


def main() -> None:
    _here = Path(__file__).resolve().parent
    _default_ckpt = (
        str(_here / "model.safetensors")
        if (_here / "model.safetensors").exists()
        else "llm/pocket-0.3B-vl/checkpoints/v1_0_lora/best_pocket_vl_v1_0_lora_step4610_bf16.pt"
    )
    p = argparse.ArgumentParser(description="Official-Metric VLM Benchmark Evaluator (v2) for MNN-Pocket-0.3B-VL")
    p.add_argument("--ckpt", type=str, default=_default_ckpt)
    p.add_argument("--tasks", type=str, default="mmstar,mmbench_cn,pope,ocrbench,textvqa,chartqa,docvqa")
    p.add_argument("--max-samples", type=int, default=200, help="0 = full split; >0 = deterministic fixed-ID sample size")
    p.add_argument("--sampling", type=str, choices=["stratified", "head"], default="stratified")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-patches", type=int, default=1024)
    p.add_argument("--device", type=str, default="auto")
    _default_vdir = str(_here / "checkpoints/rank_compare") if (_here / "checkpoints/rank_compare/config.json").exists() else ""
    p.add_argument("--vision-config-dir", type=str, default=_default_vdir, help="Local SigLIP2 config/processor dir to skip downloading base vision weights")
    p.add_argument("--out", type=str, default="", help="Summary JSON path (also saves <out_stem>.predictions.jsonl)")
    p.add_argument("--predictions-jsonl", type=str, default="", help="Explicit path for per-item predictions JSONL")
    p.add_argument("--resume", action="store_true", help="Keep already completed tasks in --out and append to .predictions.jsonl")
    p.add_argument("--rescore-jsonl", type=str, default="", help="Offline zero-GPU rescoring from an existing .predictions.jsonl")
    args = p.parse_args()

    if args.rescore_jsonl:
        rescored = rescore_predictions_jsonl(Path(args.rescore_jsonl))
        print(json.dumps(rescored, ensure_ascii=False, indent=2))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(rescored, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    _, load_pocket_vlm, pick_device = _lazy_chat_imports()
    device = pick_device(args.device)
    vdir = Path(args.vision_config_dir) if args.vision_config_dir else None
    vlm, tok, img_proc = load_pocket_vlm(Path(args.ckpt), device, vision_config_dir=vdir)

    jsonl_path_str = args.predictions_jsonl
    if not jsonl_path_str:
        if args.out:
            out_p = Path(args.out)
            jsonl_path_str = str(out_p.with_suffix(".predictions.jsonl"))
        else:
            ts = int(time.time())
            jsonl_path_str = str(_here / f"eval_preds_{ts}.predictions.jsonl")
    jsonl_path = Path(jsonl_path_str)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[JSONL] Streaming per-item predictions -> {jsonl_path}", flush=True)

    runners = {
        "mmstar": eval_mmstar,
        "mmbench_cn": eval_mmbench_cn,
        "pope": eval_pope,
        "ocrbench": eval_ocrbench,
        "textvqa": eval_textvqa,
        "chartqa": eval_chartqa,
        "docvqa": eval_docvqa,
        "infovqa": eval_infovqa,
        "ai2d": eval_ai2d,
    }
    existing_tasks: dict = {}
    if args.resume and args.out and Path(args.out).exists():
        try:
            existing_tasks = json.loads(Path(args.out).read_text(encoding="utf-8")).get("tasks", {})
        except Exception:
            existing_tasks = {}
    if args.resume and jsonl_path.exists():
        pope_cache: dict[tuple[str, int], dict] = {}
        doc_cache: dict[int, dict] = {}
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                    if rec.get("task") == "pope":
                        pope_cache[(str(rec.get("category", "")), int(rec["sample_idx"]))] = rec
                    elif rec.get("task") == "docvqa":
                        doc_cache[int(rec["sample_idx"])] = rec
                except Exception:
                    pass
        if pope_cache:
            print(f"[Resume] Loaded {len(pope_cache)} completed POPE items from {jsonl_path.name}", flush=True)
            vlm._resume_pope_cache = pope_cache
        if doc_cache:
            print(f"[Resume] Loaded {len(doc_cache)} completed DocVQA items from {jsonl_path.name}", flush=True)
            vlm._resume_docvqa_cache = doc_cache

    results = {
        "evaluator_version": "2.0-official",
        "ckpt": args.ckpt,
        "max_samples": args.max_samples,
        "sampling": "full" if args.max_samples <= 0 else args.sampling,
        "seed": args.seed,
        "predictions_jsonl": str(jsonl_path),
        "tasks": dict(existing_tasks),
    }
    open_mode = "a" if (args.resume and jsonl_path.exists()) else "w"
    with open(jsonl_path, open_mode, encoding="utf-8") as pred_fp:
        for t in [x.strip().lower() for x in args.tasks.split(",") if x.strip()]:
            if t not in runners:
                print(f"[Skip] Unknown task: {t}")
                continue
            if args.resume and t in results["tasks"]:
                print(f"[Resume] Skipping already-completed task: {t.upper()}", flush=True)
                continue
            label_n = "FULL" if args.max_samples <= 0 else f"n={args.max_samples} ({args.sampling}, seed={args.seed})"
            print(f"\n=== Running {t.upper()} [{label_n}] ===", flush=True)
            results["tasks"][t] = runners[t](
                vlm, tok, img_proc, device, args.max_samples, args.max_patches,
                sampling=args.sampling, seed=args.seed, pred_fp=pred_fp,
            )
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()
            print(f"==> {t.upper()} Result: {json.dumps(results['tasks'][t], ensure_ascii=False)}", flush=True)
            if args.out:
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ BENCHMARK SUMMARY (v2.0 Official) ================")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved summary -> {args.out}\nSaved raw predictions -> {jsonl_path}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
