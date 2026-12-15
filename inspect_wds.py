#!/usr/bin/env python3
"""Audit WebDataset .tar shards: category distribution, aspect-ratio preservation, text lengths & sample preview."""

from __future__ import annotations

import argparse
import collections
import io
import json
import os
import random
import tarfile
from pathlib import Path

from PIL import Image


def audit_shards(paths: list[Path], max_samples: int = 5000, show_samples: int = 3) -> None:
    cats = collections.Counter()
    has_img_cnt = collections.Counter()
    aspect_buckets = collections.Counter()
    asst_lens: list[int] = []
    think_leaks = 0
    bad_imgs = 0
    examples: list[dict] = []
    total = 0

    for sp in paths:
        cur_jpg: dict[str, bytes] = {}
        with tarfile.open(sp, "r") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                stem, ext = os.path.splitext(m.name)
                f = tf.extractfile(m)
                if f is None:
                    continue
                data = f.read()
                if ext == ".jpg":
                    cur_jpg[stem] = data
                elif ext == ".json":
                    meta = json.loads(data.decode("utf-8"))
                    total += 1
                    cats[meta.get("category", "unknown")] += 1
                    has_img = bool(meta.get("has_image", True))
                    has_img_cnt[has_img] += 1
                    msgs = meta.get("messages") or []
                    for msg in msgs:
                        if msg.get("role") == "assistant":
                            c = msg.get("content", "")
                            asst_lens.append(len(c))
                            if "<think>" in c:
                                think_leaks += 1
                    if has_img:
                        jb = cur_jpg.pop(stem, None)
                        if not jb:
                            bad_imgs += 1
                        else:
                            try:
                                im = Image.open(io.BytesIO(jb))
                                w, h = im.size
                                ratio = w / max(1, h)
                                if ratio > 1.15:
                                    aspect_buckets["landscape (W>H)"] += 1
                                elif ratio < 0.87:
                                    aspect_buckets["portrait (H>W)"] += 1
                                else:
                                    aspect_buckets["square (~1:1)"] += 1
                                if len(examples) < show_samples and random.random() < 0.05:
                                    examples.append({"size": (w, h), "category": meta.get("category"), "messages": msgs[:2]})
                            except Exception:
                                bad_imgs += 1
                    if total >= max_samples:
                        break
        if total >= max_samples:
            break

    print(f"=== Audited {total:,} samples across {len(paths)} shard(s) ===")
    print("Has Image:", dict(has_img_cnt), f"| bad_imgs={bad_imgs} | <think>_leaks={think_leaks}")
    print("Aspect Ratios:", dict(aspect_buckets))
    if asst_lens:
        asst_lens.sort()
        print(f"Assistant char len: min={asst_lens[0]} p50={asst_lens[len(asst_lens)//2]} p95={asst_lens[int(len(asst_lens)*0.95)]} max={asst_lens[-1]}")
    print("Category Distribution:")
    for k, v in cats.most_common():
        print(f"  {k:35s}: {v:7,} ({100.0 * v / max(1, total):5.1f}%)")
    print("\nSample Previews:")
    for i, ex in enumerate(examples, 1):
        u = ex["messages"][0]["content"][:120].replace("\n", " ")
        a = ex["messages"][1]["content"][:160].replace("\n", " ")
        print(f"  [{i}] {ex['category']} | img={ex['size']}\n      U: {u}\n      A: {a}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("shards", nargs="+", help="One or more .tar shard paths")
    p.add_argument("--max-samples", type=int, default=10_000)
    args = p.parse_args()
    audit_shards([Path(s) for s in args.shards], max_samples=args.max_samples)


if __name__ == "__main__":
    main()
