#!/usr/bin/env python3
"""Adaptive NaFlex-AnyRes tiling helper shared across training, inference, and evaluation.

Two-tier resolution strategy designed for SigLIP2-NaFlex (patch=16, native cap 1024 patches):
  1. Small / medium images (max(W, H) <= 900 and aspect < 2.0):
       Single frame at `single_max_patches=1024` (~512x512, <= 272 visual tokens w/ newline).
  2. Large / dense / long-aspect images (A4 scans, dense charts, 9:16 mobile screenshots):
       1 global thumbnail + adaptive local grid (2x2, 1x3 vertical, or 2x1/3x1 horizontal),
       each tile at `tile_max_patches=576` (zero black-border padding, <= 780 visual tokens).
"""

from __future__ import annotations

import math
from typing import Optional

from PIL import Image


def choose_anyres_grid(
    width: int,
    height: int,
    anyres_min_edge: int = 900,
    anyres_aspect_thresh: float = 2.0,
    max_tiles: int = 9,
    single_max_patches: int = 1024,
) -> Optional[tuple[int, int]]:
    """Return (rows, cols) local crop grid, or None for single-frame high-res mode."""
    w, h = max(1, int(width)), max(1, int(height))
    # Guard: if native 1:1 image already fits inside single_max_patches (e.g. 240x40 formula
    # or 180x32 OCR line strip -> ~45 patches << 1024), NEVER over-tile it into 4-5 tiles!
    native_patches = math.ceil(w / 16) * math.ceil(h / 16)
    if max(w, h) <= anyres_min_edge and native_patches <= single_max_patches:
        return None
    aspect = max(h / w, w / h)
    if max(w, h) <= anyres_min_edge and aspect < anyres_aspect_thresh:
        return None
    ratio_hw = h / w
    ratio_wh = w / h
    if ratio_hw >= 1.75:
        return (3, 1)  # Tall mobile screenshot / vertical scroll (1 global + 3 vertical)
    if ratio_wh >= 3.2 and max_tiles >= 4:
        return (1, 4)  # Ultra-wide URL / terminal strip (1 global + 4 horizontal)
    if ratio_wh >= 2.4:
        return (1, 3)  # Wide terminal / strip
    if w >= 1800 and h >= 1800 and max_tiles >= 9:
        return (3, 3)  # Ultra-dense high-res document / multi-column page (1 global + 9 tiles)
    if w >= 1400 and ratio_wh >= 1.22 and max_tiles >= 6:
        return (2, 3)  # High-res wide desktop screenshot / webpage / table (1 global + 6 crisp tiles)
    if h >= 1400 and ratio_hw >= 1.22 and max_tiles >= 6:
        return (3, 2)  # High-res portrait A4 (1.41) & US Letter (1.29) document (1 global + 6 crisp tiles)
    if ratio_wh >= 1.75:
        return (1, 2)  # Medium 16:9 wide terminal / slide
    return (2, 2)      # A4 document / dense chart / large photo (1 global + 4 quadrants)


def split_anyres_naflex(
    image: Image.Image,
    enable_anyres: bool = True,
    single_max_patches: int = 1024,
    tile_max_patches: int = 576,
    anyres_min_edge: int = 900,
    anyres_aspect_thresh: float = 2.0,
    overlap_px: int = 16,
    max_tiles: int = 9,
) -> tuple[list[Image.Image], list[int]]:
    """Split an RGB PIL image into NaFlex tiles with optional boundary overlap.

    `overlap_px > 0` expands interior crop boundaries outward by `overlap_px` pixels so
    Chinese characters and multi-digit numbers straddling a seam remain intact in at least
    one tile, at zero extra visual-token cost.
    """
    im = image.convert("RGB")
    if not enable_anyres:
        return [im], [single_max_patches]

    w, h = im.size
    grid = choose_anyres_grid(
        w,
        h,
        anyres_min_edge=anyres_min_edge,
        anyres_aspect_thresh=anyres_aspect_thresh,
        max_tiles=max_tiles,
        single_max_patches=single_max_patches,
    )
    if grid is None:
        return [im], [single_max_patches]

    rows, cols = grid
    ov = max(0, int(overlap_px))
    tiles: list[Image.Image] = [im]  # Tile 0 = full-image global overview
    for r in range(rows):
        y0 = int(round(r * h / rows))
        y1 = int(round((r + 1) * h / rows))
        if ov > 0:
            if r > 0:
                y0 = max(0, y0 - ov)
            if r < rows - 1:
                y1 = min(h, y1 + ov)
        if y1 <= y0:
            continue
        for c in range(cols):
            x0 = int(round(c * w / cols))
            x1 = int(round((c + 1) * w / cols))
            if ov > 0:
                if c > 0:
                    x0 = max(0, x0 - ov)
                if c < cols - 1:
                    x1 = min(w, x1 + ov)
            if x1 <= x0:
                continue
            tiles.append(im.crop((x0, y0, x1, y1)))

    budgets = [tile_max_patches] * len(tiles)
    return tiles, budgets


def collate_anyres_tiles(
    images: list[Optional[Image.Image]],
    img_proc,
    enable_anyres: bool = True,
    single_max_patches: int = 1024,
    tile_max_patches: int = 576,
    overlap_px: int = 16,
    max_tiles: int = 9,
) -> dict:
    """Process a batch of optional PIL images into compact bucketed NaFlex vision tensors.

    Groups tiles by patch budget (e.g., 576 vs 1024) so 576-patch AnyRes tiles are never
    padded up to 1024 patches during ViT self-attention (saves ~3x ViT FLOPs on mixed batches).
    """
    tile_counts: list[int] = []
    bucket_imgs: dict[int, list[Image.Image]] = {}
    bucket_order: dict[int, list[int]] = {}
    global_idx = 0

    for im in images:
        if im is None:
            tile_counts.append(0)
            continue
        tiles, budgets = split_anyres_naflex(
            im,
            enable_anyres=enable_anyres,
            single_max_patches=single_max_patches,
            tile_max_patches=tile_max_patches,
            overlap_px=overlap_px,
            max_tiles=max_tiles,
        )
        tile_counts.append(len(tiles))
        for t_im, b in zip(tiles, budgets):
            bucket_imgs.setdefault(b, []).append(t_im)
            bucket_order.setdefault(b, []).append(global_idx)
            global_idx += 1

    buckets: list[dict] = []
    for budget, imgs_b in sorted(bucket_imgs.items()):
        out = img_proc(images=imgs_b, max_num_patches=budget, return_tensors="pt")
        buckets.append(
            {
                "max_patches": budget,
                "order": bucket_order[budget],
                "pixel_values": out["pixel_values"],
                "pixel_attention_mask": out["pixel_attention_mask"],
                "spatial_shapes": out["spatial_shapes"],
            }
        )

    return {
        "tile_counts": tile_counts,
        "total_tiles": global_idx,
        "buckets": buckets,
    }
