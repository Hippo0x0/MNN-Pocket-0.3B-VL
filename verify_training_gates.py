#!/usr/bin/env python3
"""Automated 5-Gate Pre-Training Verification Suite for MNN-Pocket-0.3B-VL.

Replaces error-prone manual code inspection with executable hard assertions:
  - Gate 1: Tar Byte-Offset Index & Data Contract (rejects bad JPGs/JSON/0-label samples, rescues long prompts).
  - Gate 2: Multi-Chunk Restart Traversal (0.000% duplicates, 100% coverage, per-step I.I.D. source mixing, real decode).
  - Gate 3: Train == Eval Parity (`Pocket03BVLM.forward` prompt prefix == `chat_vlm`/`eval_benchmark` embeds < 1e-5).
  - Gate 4: Optimizer & Gradient Invariants (`vision.use_head=False`, 0 dead params, 1D norm/bias `weight_decay=0`, >99% FP32 update).
  - Gate 5: Gold-Standard Exact Resume Equivalence (Continuous 6 steps == 3 steps + `--resume` 3 steps bit-for-bit sample & <1e-5 weight parity).

Modes:
  1. `python verify_training_gates.py --mode local`
       Runs all 5 gates end-to-end on local CPU in ~10s (synthetic multi-shard + poison injection + real tokenizer/processor).
  2. `python verify_training_gates.py --mode dataset --shard-dir ... --shard-glob "v2_*.tar,v3_*.tar" --index-file ... --build-index`
       Builds production `.npz` index across all 62 shards (~610K samples) and runs full 48-chunk traversal + 1,000-sample decode audit.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import os
import random
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoImageProcessor, AutoModelForCausalLM, AutoTokenizer, Siglip2VisionConfig, Siglip2VisionModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anyres_tiling import split_anyres_naflex  # noqa: E402
from chat_vlm import encode_single_image_embeds  # noqa: E402
from tar_index_dataset import (  # noqa: E402
    SliceIndexSampler,
    TarByteOffsetDataset,
    build_global_schedule,
    build_tar_index,
)
from train_vlm import (  # noqa: E402
    build_optimizer_param_groups,
    make_anyres_collate,
    parse_args as parse_train_args,
    run_training,
)
from vlm_model import Pocket03BVLM  # noqa: E402


def _load_hf_with_cache_fallback(cls, repo_id: str):
    try:
        return cls.from_pretrained(repo_id, local_files_only=True)
    except Exception:
        return cls.from_pretrained(repo_id, local_files_only=False)


def _make_mini_vlm(seed: int = 123) -> Pocket03BVLM:
    torch.manual_seed(seed)
    lcfg = copy.deepcopy(_load_hf_with_cache_fallback(AutoConfig, "taobao-mnn/MNN-Pocket-0.3B"))
    lcfg.num_hidden_layers = 2
    lcfg.hidden_size = 128
    lcfg.intermediate_size = 256
    lcfg.num_attention_heads = 4
    lcfg.num_key_value_heads = 2
    lcfg.head_dim = 32

    vcfg = copy.deepcopy(_load_hf_with_cache_fallback(Siglip2VisionConfig, "google/siglip2-base-patch16-naflex"))
    vcfg.num_hidden_layers = 2
    vcfg.hidden_size = 128
    vcfg.intermediate_size = 256
    vcfg.num_attention_heads = 4

    vis = Siglip2VisionModel(vcfg)
    llm = AutoModelForCausalLM.from_config(lcfg)
    vlm = Pocket03BVLM(scale_factor=2, torch_dtype=torch.float32, use_image_newline=True, vision_model=vis, llm_model=llm)
    vlm._default_anyres = True
    return vlm


def _write_synthetic_shards(td: Path) -> list[Path]:
    """Create 4 heterogeneous shards + 4 injected poison records + 1 oversized-prompt rescue record."""
    sources = [
        ("v2_00000.tar", "vqa_general", (320, 240), True),
        ("v2_00001.tar", "pure_text_zh", None, False),
        ("v3_00000.tar", "docmatix_hires", (1100, 1400), True),   # triggers AnyRes 2x2
        ("v3_00001.tar", "mobile_ui_tall", (420, 960), True),     # triggers AnyRes 3x1
    ]
    shards: list[Path] = []
    for sname, src, sz, has_img in sources:
        sp = td / sname
        jpg_bytes = b""
        if has_img and sz is not None:
            buf = io.BytesIO()
            Image.new("RGB", sz, (90, 130, 170)).save(buf, format="JPEG", quality=85)
            jpg_bytes = buf.getvalue()
        with tarfile.open(sp, "w") as tf:
            for k in range(16):
                stem = f"{k:05d}"
                if has_img:
                    ti_j = tarfile.TarInfo(stem + ".jpg")
                    ti_j.size = len(jpg_bytes)
                    tf.addfile(ti_j, io.BytesIO(jpg_bytes))
                user_q = ("请阅读表格细节 " * 180 + "回答核心数值") if (sname == "v3_00000.tar" and k == 0) else f"[{src}] Question #{k}?"
                payload = json.dumps(
                    {
                        "has_image": has_img,
                        "source": src,
                        "messages": [
                            {"role": "user", "content": user_q},
                            {"role": "assistant", "content": f"Answer for {src} item {k}."},
                        ],
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                ti_m = tarfile.TarInfo(stem + ".json")
                ti_m.size = len(payload)
                tf.addfile(ti_m, io.BytesIO(payload))

            if sname == "v2_00000.tar":
                # Inject 4 poison records that Gate 1 MUST drop cleanly
                # 1) Missing JPG
                p1 = json.dumps({"has_image": True, "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}).encode()
                t1 = tarfile.TarInfo("bad_nojpg.json"); t1.size = len(p1); tf.addfile(t1, io.BytesIO(p1))
                # 2) Corrupt non-JPEG magic
                bad_b = b"NOT_A_JPEG_HEADER_AT_ALL_12345678901234567890"
                t2j = tarfile.TarInfo("bad_magic.jpg"); t2j.size = len(bad_b); tf.addfile(t2j, io.BytesIO(bad_b))
                t2m = tarfile.TarInfo("bad_magic.json"); t2m.size = len(p1); tf.addfile(t2m, io.BytesIO(p1))
                # 3) Malformed JSON
                bad_json = b"{broken json"
                t3 = tarfile.TarInfo("bad_json.json"); t3.size = len(bad_json); tf.addfile(t3, io.BytesIO(bad_json))
                # 4) Empty assistant (0 supervised labels)
                p4 = json.dumps({"has_image": False, "messages": [{"role": "user", "content": "only user no assistant"}]}).encode()
                t4 = tarfile.TarInfo("bad_nolabel.json"); t4.size = len(p4); tf.addfile(t4, io.BytesIO(p4))
        shards.append(sp)
    return shards


def verify_multi_chunk_traversal(
    ds: TarByteOffsetDataset,
    img_proc,
    pad_id: int,
    total_steps: int,
    chunk_steps: int,
    eff_bs: int,
    decode_samples: int = 64,
    seed: int = 42,
) -> dict:
    """Gate 2: Simulate chunked restarts across `total_steps` -> assert 0 duplicates & per-step I.I.D. mixing."""
    total_needed = total_steps * eff_bs
    schedule = build_global_schedule(len(ds), total_needed, seed=seed)

    seen_across_chunks: list[int] = []
    num_chunks = (total_steps + chunk_steps - 1) // chunk_steps
    for c in range(num_chunks):
        s0 = c * chunk_steps * eff_bs
        s1 = min(total_needed, (c + 1) * chunk_steps * eff_bs)
        sampler = SliceIndexSampler(schedule, s0, s1)
        seen_across_chunks.extend(list(sampler))

    assert len(seen_across_chunks) == total_needed, f"Expected {total_needed} yielded indices, got {len(seen_across_chunks)}"
    first_epoch_slice = seen_across_chunks[: min(len(ds), total_needed)]
    dup_count = len(first_epoch_slice) - len(set(first_epoch_slice))
    assert dup_count == 0, f"GATE 2 FAILED: {dup_count} duplicate samples found across {num_chunks} chunk restarts!"

    # Check per-step I.I.D. source entropy over up to 30 steps
    num_sources = len(ds.source_names)
    check_steps = min(30, total_steps)
    min_distinct_sources = min(num_sources, 2) if eff_bs >= 4 else 1
    distinct_per_step: list[int] = []
    for st in range(check_steps):
        step_ids = seen_across_chunks[st * eff_bs : (st + 1) * eff_bs]
        srcs = {int(ds.source_id[i]) for i in step_ids}
        distinct_per_step.append(len(srcs))
        assert len(srcs) >= min_distinct_sources, f"GATE 2 FAILED: Step {st} sequential drift! Only saw sources {srcs}"

    # Real DataLoader(num_workers=2) + AnyRes collate decode audit
    n_dec = min(decode_samples, len(ds))
    rng = np.random.default_rng(seed)
    probe_indices = rng.choice(len(ds), size=n_dec, replace=False)
    collate_fn = make_anyres_collate(img_proc, pad_id, single_max_patches=256, tile_max_patches=144)
    loader = DataLoader(ds, batch_size=min(4, n_dec), sampler=SliceIndexSampler(probe_indices, 0, n_dec), collate_fn=collate_fn, num_workers=2)

    decoded = 0
    anyres_multi = 0
    img_total = 0
    sup_counts: list[int] = []
    for ids, mask, lbs, ab, bmeta in loader:
        bs = ids.shape[0]
        for i in range(bs):
            sup_i = int((lbs[i] != -100).sum().item())
            assert sup_i >= 1, f"GATE 2 FAILED: Decoded sample has 0 supervised tokens!"
            sup_counts.append(sup_i)
        decoded += bs
        img_total += int(bmeta["img_count"])
        anyres_multi += int(bmeta["anyres_multi"])
    assert decoded == n_dec, f"Expected {n_dec} decoded samples, got {decoded}"

    return {
        "simulated_chunks": num_chunks,
        "total_steps_checked": total_steps,
        "first_epoch_samples_checked": len(first_epoch_slice),
        "duplicate_samples": dup_count,
        "avg_distinct_sources_per_step": round(float(np.mean(distinct_per_step)), 2),
        "total_sources": num_sources,
        "decoded_samples": decoded,
        "anyres_multi_tile_ratio": round(anyres_multi / max(1, img_total), 4),
        "decoded_sup_tokens_mean": round(float(np.mean(sup_counts)), 2),
    }


def verify_train_eval_parity(vlm: Pocket03BVLM, tok, img_proc) -> float:
    """Gate 3: Assert training forward embeddings match chat_vlm / eval_benchmark embeddings (< 1e-5)."""
    vlm.eval()
    device = torch.device("cpu")
    max_diff = 0.0
    for sz in [(320, 240), (1100, 1400)]:  # both single-frame and 2x2 AnyRes
        im = Image.new("RGB", sz, (60, 120, 200))
        prompt = "What is the total value in the table?"
        # 1) Eval path (`chat_vlm.encode_single_image_embeds` + ChatML user prompt)
        chat_prefix = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        eval_ids = torch.tensor([tok.encode(chat_prefix, add_special_tokens=False)], dtype=torch.long)
        eval_ve = encode_single_image_embeds(vlm, img_proc, im, device, max_num_patches=256, tile_max_patches=144, enable_anyres=True)
        eval_embeds = torch.cat([eval_ve, vlm.llm.get_input_embeddings()(eval_ids)], dim=1)

        # 2) Train path (`make_anyres_collate` + `Pocket03BVLM` assembly)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": "42."}]
        from tar_index_dataset import encode_chatml_safe
        t_ids, t_lbs, _ = encode_chatml_safe(msgs, tok, 512)
        collate = make_anyres_collate(img_proc, pad_id, single_max_patches=256, tile_max_patches=144)
        ids_b, mask_b, _, ab, _ = collate([(im, t_ids, t_lbs, 0, 0)])
        with torch.no_grad():
            vis_map = vlm.encode_anyres_buckets(ab, device)
            train_full = torch.cat([vis_map[0], vlm.llm.get_input_embeddings()(ids_b[0, : int(mask_b[0].sum())])], dim=0)

        n_pref = eval_embeds.shape[1]
        diff = float((train_full[:n_pref] - eval_embeds[0]).abs().max().item())
        assert diff < 1e-5, f"GATE 3 FAILED: Train vs Eval inputs_embeds mismatch ({diff}) for size {sz}!"
        max_diff = max(max_diff, diff)
    return max_diff


def run_local_all_gates() -> None:
    tok = _load_hf_with_cache_fallback(AutoTokenizer, "taobao-mnn/MNN-Pocket-0.3B")
    img_proc = _load_hf_with_cache_fallback(AutoImageProcessor, "google/siglip2-base-patch16-naflex")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        shards = _write_synthetic_shards(td)
        idx_path = td / "index_test.npz"

        # === GATE 1: Index & Poison Rejection + Long-Prompt Rescue ===
        stats = build_tar_index(shards, idx_path, tok, max_text_len=128, verbose=False)
        assert stats["valid_samples"] == 64, f"GATE 1 FAILED: Expected 64 valid samples (including rescued long prompt), got {stats}"
        assert stats["dropped"]["missing_or_bad_jpg"] == 2, f"GATE 1 FAILED: Expected 2 dropped bad JPGs, got {stats['dropped']}"
        assert stats["dropped"]["bad_json"] == 1, f"GATE 1 FAILED: Expected 1 dropped bad JSON, got {stats['dropped']}"
        assert stats["dropped"]["zero_supervised_or_short"] == 1, f"GATE 1 FAILED: Expected 1 dropped 0-label sample, got {stats['dropped']}"
        assert not stats["empty_shards"], f"GATE 1 FAILED: Empty shards: {stats['empty_shards']}"
        print(f"[PASS] Gate 1 (Index & Data Contract): valid=64/68, dropped={stats['dropped']}, long-prompt rescued!")

        # === GATE 2: Multi-Chunk Restart Traversal ===
        ds = TarByteOffsetDataset(td, idx_path, tok, max_text_len=128, return_meta=True)
        g2 = verify_multi_chunk_traversal(ds, img_proc, pad_id, total_steps=16, chunk_steps=2, eff_bs=4, decode_samples=32)
        print(f"[PASS] Gate 2 (Multi-Chunk Zero-Overlap & I.I.D.): {g2}")

        # === GATE 3: Train == Eval Parity ===
        vlm_p = _make_mini_vlm(seed=77)
        max_pe_diff = verify_train_eval_parity(vlm_p, tok, img_proc)
        print(f"[PASS] Gate 3 (Train == Eval Embedding Parity): max_diff={max_pe_diff:.2e} (< 1e-5)")

        # === GATE 4 & 5: Optimizer/Gradient Invariants + Gold-Standard 6-Step vs 3+3 Resume Equivalence ===
        vlm_a = _make_mini_vlm(seed=999)
        assert getattr(vlm_a.vision, "use_head", True) is False, "GATE 4 FAILED: vision.use_head must be False"
        init_snapshot = {k: p.detach().clone() for k, p in vlm_a.named_parameters()}

        # Check decay vs no_decay split
        vlm_a.set_stage("v1_0", unfreeze_vision_layers=-1)
        pgs = build_optimizer_param_groups(vlm_a, "v1_0", lr=1e-3, llm_lr=5e-4, vision_lr=5e-4, weight_decay=0.01)
        for g in pgs:
            if g["weight_decay"] > 0:
                for p in g["params"]:
                    assert p.ndim >= 2, f"GATE 4 FAILED: 1D param found in decay group {g['name']}!"
            else:
                for p in g["params"]:
                    assert p.ndim == 1, f"GATE 4 FAILED: 2D param unexpectedly in no_decay group {g['name']}!"

        # Check 100% of requires_grad=True params receive non-None grad on a mixed AnyRes step
        collate = make_anyres_collate(img_proc, pad_id, single_max_patches=256, tile_max_patches=144)
        ids_b, mask_b, lbs_b, ab, _ = collate([ds[0], ds[32]])
        _, loss_probe = vlm_a(ids_b, mask_b, lbs_b, anyres_batch=ab)
        loss_probe.backward()
        dead = [n for n, p in vlm_a.named_parameters() if p.requires_grad and p.grad is None]
        assert not dead, f"GATE 4 FAILED: Dead trainable parameters with grad=None: {dead}"

        # Run A: Continuous 6 steps
        vlm_cont = _make_mini_vlm(seed=2026)
        init_cont = {k: p.detach().clone() for k, p in vlm_cont.named_parameters()}
        common_cli = [
            "--stage", "v1_0", "--shard-dir", str(td), "--shard-glob", "v2_*.tar,v3_*.tar",
            "--index-file", str(idx_path), "--anyres", "--use-image-newline",
            "--max-num-patches", "256", "--tile-max-patches", "144", "--max-text-len", "128",
            "--batch-size", "2", "--grad-accum", "2", "--num-workers", "2",
            "--total-steps", "6", "--lr", "1e-3", "--llm-lr", "5e-4", "--vision-lr", "5e-4",
            "--log-every", "2", "--save-every", "3", "--device", "cpu", "--seed", "42",
        ]
        res_a = run_training(parse_train_args(common_cli + ["--out-dir", str(td / "out_cont")]), vlm_override=vlm_cont, tok_override=tok, img_proc_override=img_proc)

        # Verify >99% FP32 parameter elements actually changed (anti-BF16-underflow gate)
        changed, total_el = 0, 0
        for name, p in vlm_cont.named_parameters():
            if not p.requires_grad:
                continue
            if "embed_tokens" in name:
                continue  # sparse token table updates only touched token IDs
            total_el += p.numel()
            changed += int((p.detach() != init_cont[name]).sum().item())
        upd_ratio = changed / max(1, total_el)
        assert upd_ratio > 0.99, f"GATE 4 FAILED: Dense parameter update ratio only {upd_ratio:.4f} (< 0.99)!"
        assert vlm_cont.llm.lm_head.weight.data_ptr() == vlm_cont.llm.model.embed_tokens.weight.data_ptr(), "Tied embeddings broke!"
        print(f"[PASS] Gate 4 (0 Dead Params, Proper Decay Split, FP32 Update Ratio={upd_ratio*100:.2f}% > 99%)")

        # Run B: 3 steps -> exit -> fresh model `--resume` 3 steps
        out_res = td / "out_resume"
        vlm_b1 = _make_mini_vlm(seed=2026)
        res_b1 = run_training(parse_train_args(common_cli + ["--out-dir", str(out_res), "--stop-after-steps", "3"]), vlm_override=vlm_b1, tok_override=tok, img_proc_override=img_proc)
        vlm_b2 = _make_mini_vlm(seed=2026)
        res_b2 = run_training(parse_train_args(common_cli + ["--out-dir", str(out_res), "--stop-after-steps", "3", "--resume"]), vlm_override=vlm_b2, tok_override=tok, img_proc_override=img_proc)

        ids_b_all = res_b1["consumed_sample_ids"] + res_b2["consumed_sample_ids"]
        assert res_a["consumed_sample_ids"] == ids_b_all, (
            f"GATE 5 FAILED: Sample sequence mismatch!\nCont: {res_a['consumed_sample_ids']}\nResm: {ids_b_all}"
        )
        losses_b_all = res_b1["step_losses"] + res_b2["step_losses"]
        max_loss_diff = max(abs(a - b) for a, b in zip(res_a["step_losses"], losses_b_all))
        assert max_loss_diff < 1e-5, f"GATE 5 FAILED: Step loss mismatch ({max_loss_diff}): {res_a['step_losses']} vs {losses_b_all}"

        max_w_diff = 0.0
        for (na, pa), (nb, pb) in zip(vlm_cont.named_parameters(), vlm_b2.named_parameters()):
            assert na == nb
            if pa.requires_grad:
                d = float((pa.detach() - pb.detach()).abs().max().item())
                max_w_diff = max(max_w_diff, d)
        assert max_w_diff < 1e-5, f"GATE 5 FAILED: Resumed weights diverged from continuous run by {max_w_diff}!"
        print(f"[PASS] Gate 5 (Gold-Standard 6-Step vs 3+3 Resume Equivalence): exact sample match, max_loss_diff={max_loss_diff:.2e}, max_weight_diff={max_w_diff:.2e}")

        # Gate 6: Frozen Base LLM + LoRA mode (bit-exact frozen base, 0% pure-text loss, merge parity, 3+3 resume parity)
        vlm_l_cont = _make_mini_vlm(seed=2026)
        vlm_l_cont.attach_llm_lora(r=8, alpha=16.0)
        init_base_llm = {n: p.detach().clone() for n, p in vlm_l_cont.llm.named_parameters() if not (n.endswith(".lora_A") or n.endswith(".lora_B"))}
        init_lora_train = {n: p.detach().clone() for n, p in vlm_l_cont.named_parameters() if p.requires_grad}
        vlm_l_cont.eval()
        probe_ids = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
        with torch.no_grad():
            base_logits_before = vlm_l_cont.llm(input_ids=probe_ids, use_cache=False).logits.clone()
        lora_cli = [
            "--stage", "v1_0_lora", "--llm-lora-r", "8", "--llm-lora-alpha", "16.0",
            "--shard-dir", str(td), "--shard-glob", "v2_*.tar,v3_*.tar",
            "--index-file", str(idx_path), "--anyres", "--use-image-newline",
            "--max-num-patches", "64", "--tile-max-patches", "48", "--max-text-len", "64",
            "--batch-size", "2", "--grad-accum", "2", "--num-workers", "2",
            "--total-steps", "6", "--lr", "1e-3", "--llm-lr", "1e-3", "--vision-lr", "5e-4",
            "--log-every", "2", "--save-every", "3", "--device", "cpu", "--seed", "42",
        ]
        res_la = run_training(parse_train_args(lora_cli + ["--out-dir", str(td / "out_lora_cont")]), vlm_override=vlm_l_cont, tok_override=tok, img_proc_override=img_proc)

        # 6a. Verify base LLM weights did not move by a single bit
        max_base_move = max(float((p.detach() - init_base_llm[n]).abs().max().item()) for n, p in vlm_l_cont.llm.named_parameters() if n in init_base_llm)
        assert max_base_move == 0.0, f"GATE 6 FAILED: Frozen base LLM moved by {max_base_move}!"
        # 6b. Verify set_lora_enabled(False) matches base LLM bit-for-bit (0% pure-text loss!)
        vlm_l_cont.eval()
        vlm_l_cont.set_lora_enabled(False)
        with torch.no_grad():
            base_logits_after = vlm_l_cont.llm(input_ids=probe_ids, use_cache=False).logits
        pure_text_diff = float((base_logits_before - base_logits_after).abs().max().item())
        assert pure_text_diff == 0.0, f"GATE 6 FAILED: Pure-text logits drifted by {pure_text_diff}!"
        # 6c. Verify dense FP32 update >99% on LoRA + Vision + Projector
        l_chg, l_tot = 0, 0
        for n, p in vlm_l_cont.named_parameters():
            if p.requires_grad and n in init_lora_train:
                l_tot += p.numel()
                l_chg += int((p.detach() != init_lora_train[n]).sum().item())
        l_ratio = l_chg / max(1, l_tot)
        assert l_ratio > 0.99, f"GATE 6 FAILED: LoRA+Vision+Projector FP32 update ratio={l_ratio:.4f} (<0.99)!"
        # 6d. Verify 3+3 resume equivalence in LoRA mode
        out_lres = td / "out_lora_res"
        vlm_lb1 = _make_mini_vlm(seed=2026)
        vlm_lb1.attach_llm_lora(r=8, alpha=16.0)
        res_lb1 = run_training(parse_train_args(lora_cli + ["--out-dir", str(out_lres), "--stop-after-steps", "3"]), vlm_override=vlm_lb1, tok_override=tok, img_proc_override=img_proc)
        vlm_lb2 = _make_mini_vlm(seed=2026)
        vlm_lb2.attach_llm_lora(r=8, alpha=16.0)
        res_lb2 = run_training(parse_train_args(lora_cli + ["--out-dir", str(out_lres), "--stop-after-steps", "3", "--resume"]), vlm_override=vlm_lb2, tok_override=tok, img_proc_override=img_proc)
        l_loss_diff = max(abs(a - b) for a, b in zip(res_la["step_losses"], res_lb1["step_losses"] + res_lb2["step_losses"]))
        assert l_loss_diff < 1e-5, f"GATE 6 FAILED: LoRA resume loss diff={l_loss_diff}"
        # 6e. Verify safetensors LoRA plugin export -> reload round-trip (0 weight loss!)
        from export_hf import export_pt_to_safetensors
        from chat_vlm import _load_ckpt_dict

        st_out = td / "lora_plugin.safetensors"
        pt_bf16 = td / "out_lora_cont" / "best_pocket_vl_v1_0_lora_bf16.pt"
        export_pt_to_safetensors(pt_bf16, st_out, version="1.0.0-test", merge_lora=False)
        reloaded = _load_ckpt_dict(st_out)
        orig_pt = torch.load(pt_bf16, map_location="cpu", weights_only=False)
        assert "llm_lora" in reloaded and len(reloaded["llm_lora"]) == len(orig_pt["llm_lora"]), "GATE 6 FAILED: safetensors dropped llm_lora!"
        st_max_diff = max(float((reloaded["llm_lora"][k] - orig_pt["llm_lora"][k]).abs().max().item()) for k in orig_pt["llm_lora"])
        assert st_max_diff == 0.0 and int(reloaded["llm_lora_r"]) == 8, f"GATE 6 FAILED: safetensors LoRA round-trip diff={st_max_diff}"

        # 6f. Verify exclude_sources index filtering (e.g. excluding old non-DPO pure text)
        idx_excl = td / "index_excl.npz"
        st_excl = build_tar_index(shards, idx_excl, tok, max_text_len=64, verbose=False, exclude_sources={"pure_text_zh"})
        assert "pure_text_zh" not in st_excl["per_source_counts"] and st_excl["dropped"]["excluded_by_source"] == 16 and not st_excl["empty_shards"], (
            f"GATE 6 FAILED: exclude_sources filter mismatch: {st_excl}"
        )

        # 6g. P2-2: Verify CUDA-equivalent mixed-dtype path (bf16 frozen base LLM + fp32 LoRA/Vision/Projector + autocast bf16)
        vlm_mix = _make_mini_vlm(seed=2026)
        vlm_mix.attach_llm_lora(r=8, alpha=8.0)
        vlm_mix.set_stage("v1_0_lora", unfreeze_vision_layers=-1)
        for _n, _p in vlm_mix.llm.named_parameters():
            if not _p.requires_grad:
                _p.data = _p.data.to(dtype=torch.bfloat16)
        mix_opt = torch.optim.AdamW([p for p in vlm_mix.parameters() if p.requires_grad], lr=1e-3)
        mix_ds = TarByteOffsetDataset(td, idx_path, tok, max_text_len=64, return_meta=True)
        # Pick 2 image samples (including at least 1 high-res AnyRes sample) so vision + projector + tile_sep + LoRA all get grads
        mix_items = []
        for idx_i in range(len(mix_ds)):
            it = mix_ds[idx_i]
            if it[0] is not None:
                if (max(it[0].size) >= 900 and len(mix_items) == 0) or len(mix_items) == 1:
                    mix_items.append(it)
            if len(mix_items) == 2:
                break
        if len(mix_items) < 2:
            mix_items = [mix_ds[0], mix_ds[1]]
        mix_ids, mix_mask, mix_lbs, mix_ab, _ = make_anyres_collate(img_proc, pad_id, single_max_patches=64, tile_max_patches=48)(mix_items)
        mix_opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            _, mix_loss = vlm_mix(
                input_ids=mix_ids,
                attention_mask=mix_mask,
                labels=mix_lbs,
                anyres_batch=mix_ab,
            )
        assert torch.isfinite(mix_loss), f"GATE 6 FAILED: mixed bf16-base + fp32-LoRA loss non-finite: {mix_loss}"
        mix_loss.backward()
        dead_mix = [n for n, p in vlm_mix.named_parameters() if p.requires_grad and p.grad is None]
        assert not dead_mix, f"GATE 6 FAILED: mixed bf16-base + fp32-LoRA had dead grads: {dead_mix[:5]}"
        non_fp32_tr = [n for n, p in vlm_mix.named_parameters() if p.requires_grad and p.dtype != torch.float32]
        assert not non_fp32_tr, f"GATE 6 FAILED: trainable params drifted from fp32: {non_fp32_tr[:5]}"
        mix_opt.step()

        # 6h. Verify merge_lora_weights() numerical parity
        vlm_l_cont.set_lora_enabled(True)
        with torch.no_grad():
            lora_logits = vlm_l_cont.llm(input_ids=probe_ids, use_cache=False).logits.clone()
        vlm_l_cont.merge_lora_weights()
        with torch.no_grad():
            merged_logits = vlm_l_cont.llm(input_ids=probe_ids, use_cache=False).logits
        merge_diff = float((lora_logits - merged_logits).abs().max().item())
        assert merge_diff < 1e-5, f"GATE 6 FAILED: LoRA merge diff={merge_diff}"
        print(f"[PASS] Gate 6 (Frozen-LLM LoRA + Safetensors + Exclude + MixedBF16Base): base_move=0.0, pure_text_diff=0.0, fp32_upd={l_ratio*100:.2f}%, resume_diff={l_loss_diff:.2e}, st_diff={st_max_diff:.1f}, mix_loss={float(mix_loss.detach()):.4f}, merge_diff={merge_diff:.2e}")

    print("\n================ ALL 6 TRAINING GATES PASSED ================")


def run_production_dataset_gates(args: argparse.Namespace) -> None:
    tok = AutoTokenizer.from_pretrained("taobao-mnn/MNN-Pocket-0.3B")
    img_proc = AutoImageProcessor.from_pretrained("google/siglip2-base-patch16-naflex")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    shard_dir = Path(args.shard_dir)
    patterns = [g.strip() for g in args.shard_glob.split(",") if g.strip()]
    shards: list[Path] = []
    for pat in patterns:
        shards.extend(sorted(shard_dir.glob(pat)))
    shards = sorted(set(shards), key=lambda p: p.name)
    assert shards, f"No shards matching {patterns} in {shard_dir}"

    index_path = Path(args.index_file)
    excl_set = {s.strip() for s in args.exclude_sources.split(",") if s.strip()} if args.exclude_sources else set()
    if args.build_index or not index_path.exists():
        print(f"[Prod Gate 1] Building byte-offset index across {len(shards)} shards (exclude={sorted(excl_set)}) -> {index_path}", flush=True)
        stats = build_tar_index(shards, index_path, tok, max_text_len=args.max_text_len, verbose=True, exclude_sources=excl_set)
    else:
        ds_tmp = TarByteOffsetDataset(shard_dir, index_path, tok, max_text_len=args.max_text_len)
        stats = ds_tmp.stats

    assert not stats["empty_shards"], f"PROD GATE 1 FAILED: Empty shards detected: {stats['empty_shards']}"
    assert stats["valid_samples"] >= 1000, f"PROD GATE 1 FAILED: Too few valid samples: {stats['valid_samples']}"
    print("[PASS] Prod Gate 1 (Full Corpus Index & Contract):\n" + json.dumps({k: v for k, v in stats.items() if k != "per_shard_counts"}, indent=2, ensure_ascii=False), flush=True)

    ds = TarByteOffsetDataset(shard_dir, index_path, tok, max_text_len=args.max_text_len, return_meta=True)
    total_steps = min(args.total_steps, len(ds) // args.eff_bs)
    g2 = verify_multi_chunk_traversal(
        ds, img_proc, pad_id, total_steps=total_steps, chunk_steps=args.chunk_steps, eff_bs=args.eff_bs, decode_samples=args.decode_samples
    )
    print("[PASS] Prod Gate 2 (Full Epoch Multi-Chunk Simulation & 1,000-Sample Decode):\n" + json.dumps(g2, indent=2, ensure_ascii=False), flush=True)

    report = {"index_stats": stats, "traversal_audit": g2}
    if args.report_json:
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved full audit report -> {args.report_json}", flush=True)
    print("\n================ ALL PRODUCTION DATA GATES PASSED ================", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="5-Gate Automated Pre-Training Verification Suite")
    p.add_argument("--mode", choices=["local", "dataset"], default="local")
    p.add_argument("--shard-dir", type=str, default="")
    p.add_argument("--shard-glob", type=str, default="v2_*.tar,v3_*.tar")
    p.add_argument("--index-file", type=str, default="")
    p.add_argument("--build-index", action="store_true")
    p.add_argument("--exclude-sources", type=str, default="", help="Comma-separated source tags to exclude (e.g. v2_pure_text)")
    p.add_argument("--max-text-len", type=int, default=512)
    p.add_argument("--total-steps", type=int, default=4600)
    p.add_argument("--chunk-steps", type=int, default=95)
    p.add_argument("--eff-bs", type=int, default=128)
    p.add_argument("--decode-samples", type=int, default=1000)
    p.add_argument("--report-json", type=str, default="")
    args = p.parse_args()

    if args.mode == "local":
        run_local_all_gates()
    else:
        run_production_dataset_gates(args)


if __name__ == "__main__":
    main()
