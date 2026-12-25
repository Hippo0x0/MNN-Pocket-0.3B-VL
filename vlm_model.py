"""MNN-Pocket-0.3B-VL: SigLIP2-Base-Patch16-NaFlex + Dynamic 2x2 Pixel Shuffle + MNN-Pocket-0.3B.

100% Apache-2.0 stack:
  - Vision Encoder: google/siglip2-base-patch16-naflex (86M, native dynamic aspect ratio, no screenshot distortion)
  - Spatial Compression: Dynamic (H_p, W_p) 2x2 Pixel Shuffle (pads odd H/W by 1) -> ~4x visual token reduction
  - Projector: 2-layer GELU MLP (3072 -> 896 -> 896) + RMSNorm (~3.55M params)
  - Language Backbone: taobao-mnn/MNN-Pocket-0.3B (300M Qwen3ForCausalLM, 28L x 896d, 32K ctx, 4.1T pretrain)
"""

from __future__ import annotations

from typing import Optional
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, Siglip2VisionModel


LORA_DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    """Zero-dependency, FP32-master-safe LoRA wrapper around a frozen nn.Linear layer.

    Supports instant `enabled` toggling so pure-text inference runs on 100% untouched base LLM weights,
    while multimodal inference activates the learned low-rank visual adapter.
    """

    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.r)
        self.enabled = True
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(self.r, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        # Compute LoRA residual cleanly under both autocast(bf16) and MPS/CPU bf16/fp32
        x_d = self.dropout(x)
        a = self.lora_A.to(dtype=x_d.dtype)
        b = self.lora_B.to(dtype=x_d.dtype)
        delta = F.linear(F.linear(x_d, a), b) * self.scaling
        return out + delta.to(dtype=out.dtype)

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        """Return a plain nn.Linear with `W + scaling * (B @ A)` baked in."""
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=(self.base.bias is not None),
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        merged.weight.copy_((self.base.weight.float() + delta.to(self.base.weight.device)).to(self.base.weight.dtype))
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class NaFlexPixelShuffleProjector(nn.Module):
    """Dynamic (H_p, W_p) 2x2 Pixel Shuffle + 2-layer GELU MLP + RMSNorm + optional 2D image_newline.

    Handles arbitrary non-square NaFlex spatial grids (including odd H_p or W_p,
    e.g., iPhone 9:19 screenshots [23, 11] or 16:9 terminals [12, 21]).
    When `use_image_newline=True`, appends a learnable 2D row-end embedding after each row
    so 1D-RoPE LLMs preserve exact 2D row/column alignment for tables, charts, and documents.
    """

    def __init__(
        self,
        vis_dim: int = 768,
        llm_dim: int = 896,
        scale_factor: int = 2,
        use_image_newline: bool = False,
    ) -> None:
        super().__init__()
        self.scale_factor = scale_factor
        self.use_image_newline = use_image_newline
        in_dim = vis_dim * (scale_factor * scale_factor)
        self.fc1 = nn.Linear(in_dim, llm_dim, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(llm_dim, llm_dim, bias=True)
        self.norm = RMSNorm(llm_dim)
        if use_image_newline:
            self.image_newline = nn.Parameter(torch.randn(llm_dim) * 0.1)
            self.tile_sep = nn.Parameter(torch.randn(llm_dim) * 0.1)
        else:
            self.register_parameter("image_newline", None)
            self.register_parameter("tile_sep", None)

    def _shuffle_one(self, feat: torch.Tensor, h: int, w: int) -> tuple[torch.Tensor, int, int]:
        # feat: (h * w, D)
        s = self.scale_factor
        D = feat.shape[-1]
        grid = feat.view(h, w, D)
        pad_h = (s - (h % s)) % s
        pad_w = (s - (w % s)) % s
        if pad_h > 0 or pad_w > 0:
            # F.pad pads from last dim backwards: (D_l, D_r, W_l, W_r, H_l, H_r)
            grid = F.pad(grid, (0, 0, 0, pad_w, 0, pad_h))
        hp, wp = h + pad_h, w + pad_w
        hs, ws = hp // s, wp // s
        grid = grid.view(hs, s, ws, s, D)
        grid = grid.permute(0, 2, 1, 3, 4).contiguous()
        return grid.view(hs * ws, D * s * s), hs, ws

    def forward(self, vis_feats: torch.Tensor, spatial_shapes: torch.Tensor) -> list[torch.Tensor]:
        """Returns list of B tensors, each of shape (N_vis_i, llm_dim)."""
        B = vis_feats.shape[0]
        chunks: list[torch.Tensor] = []
        lengths: list[int] = []
        grids: list[tuple[int, int]] = []
        for i in range(B):
            h = int(spatial_shapes[i, 0].item())
            w = int(spatial_shapes[i, 1].item())
            shuffled, hs, ws = self._shuffle_one(vis_feats[i, : h * w], h, w)
            chunks.append(shuffled)
            lengths.append(shuffled.shape[0])
            grids.append((hs, ws))
        cat = torch.cat(chunks, dim=0)
        proj = self.norm(self.fc2(self.act(self.fc1(cat))))
        parts = list(torch.split(proj, lengths, dim=0))
        if not self.use_image_newline:
            return parts

        nl = self.image_newline.to(dtype=proj.dtype, device=proj.device)
        out_list: list[torch.Tensor] = []
        D = proj.shape[-1]
        for p_i, (hs, ws) in zip(parts, grids):
            grid2d = p_i.view(hs, ws, D)
            nl_col = nl.view(1, 1, D).expand(hs, 1, D)
            out_list.append(torch.cat([grid2d, nl_col], dim=1).reshape(hs * (ws + 1), D))
        return out_list


class Pocket03BVLM(nn.Module):
    """MNN-Pocket-0.3B + SigLIP2-Base-Patch16-NaFlex Multimodal VLM (supports NaFlex-AnyRes)."""

    def __init__(
        self,
        llm_model_id: str = "taobao-mnn/MNN-Pocket-0.3B",
        vision_model_id: str = "google/siglip2-base-patch16-naflex",
        scale_factor: int = 2,
        torch_dtype: torch.dtype = torch.float32,
        use_image_newline: bool = False,
        llm_lora_r: int = 0,
        llm_lora_alpha: float = 64.0,
        llm_lora_dropout: float = 0.0,
        vision_model: Optional[nn.Module] = None,
        llm_model: Optional[nn.Module] = None,
        rank_pattern: Optional[dict[str, int]] = None,
    ) -> None:
        super().__init__()
        self.llm_model_id = llm_model_id
        self.vision_model_id = vision_model_id
        self.scale_factor = scale_factor
        self.use_image_newline = use_image_newline
        self.llm_lora_r = int(llm_lora_r)
        self.llm_lora_alpha = float(llm_lora_alpha)
        self.llm_lora_dropout = float(llm_lora_dropout)

        def _load_pretrained(cls, model_id: str, dt: torch.dtype):
            try:
                return cls.from_pretrained(model_id, dtype=dt)
            except TypeError:
                return cls.from_pretrained(model_id, torch_dtype=dt)

        self.vision = (
            vision_model.to(dtype=torch_dtype)
            if vision_model is not None
            else _load_pretrained(Siglip2VisionModel, vision_model_id, torch_dtype)
        )
        # Disable unused SigLIP2 MAP pooling head (we only consume last_hidden_state):
        # avoids wasted forward FLOPs and eliminates 11 dead grad=None parameters.
        if hasattr(self.vision, "use_head"):
            self.vision.use_head = False
        if hasattr(self.vision, "head") and self.vision.head is not None:
            for p in self.vision.head.parameters():
                p.requires_grad = False

        self.llm = (
            llm_model.to(dtype=torch_dtype)
            if llm_model is not None
            else _load_pretrained(AutoModelForCausalLM, llm_model_id, torch_dtype)
        )
        vis_dim = int(self.vision.config.hidden_size)
        llm_dim = int(self.llm.config.hidden_size)
        self.projector = NaFlexPixelShuffleProjector(
            vis_dim=vis_dim,
            llm_dim=llm_dim,
            scale_factor=scale_factor,
            use_image_newline=use_image_newline,
        ).to(dtype=torch_dtype)
        if self.llm_lora_r > 0:
            self.attach_llm_lora(r=self.llm_lora_r, alpha=self.llm_lora_alpha, dropout=self.llm_lora_dropout, rank_pattern=rank_pattern)

    def attach_llm_lora(
        self,
        r: int = 32,
        alpha: float = 64.0,
        dropout: float = 0.0,
        target_names: tuple[str, ...] = LORA_DEFAULT_TARGETS,
        rank_pattern: Optional[dict[str, int]] = None,
    ) -> int:
        """Freeze base LLM weights and wrap target linear layers with LoRALinear adapters."""
        self.llm_lora_r = int(r)
        self.llm_lora_alpha = float(alpha)
        self.llm_lora_dropout = float(dropout)
        for p in self.llm.parameters():
            p.requires_grad = False
        if rank_pattern is not None:
            expected = {name for name, mod in self.llm.named_modules()
                        if name.split(".")[-1] in target_names and isinstance(mod, nn.Linear)}
            if set(rank_pattern) != expected or any(type(k) is not int or k < 1 for k in rank_pattern.values()):
                raise ValueError("Expected one positive rank per targeted linear module")
        wrapped = 0
        for name, mod in list(self.llm.named_modules()):
            leaf = name.split(".")[-1]
            if leaf in target_names and isinstance(mod, nn.Linear):
                parent_path = name.rsplit(".", 1)[0] if "." in name else ""
                parent = self.llm.get_submodule(parent_path) if parent_path else self.llm
                k = r if rank_pattern is None else rank_pattern[name]
                # Keep alpha / rank constant when the local rank changes.
                lora_mod = LoRALinear(mod, r=k, alpha=alpha * k / r, dropout=dropout)
                lora_mod.to(device=mod.weight.device)
                setattr(parent, leaf, lora_mod)
                wrapped += 1
        return wrapped

    def set_lora_enabled(self, enabled: bool) -> None:
        for mod in self.llm.modules():
            if isinstance(mod, LoRALinear):
                mod.enabled = bool(enabled)

    def lora_state_dict(self, export_dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
        return {
            k: v.detach().to(export_dtype).cpu()
            for k, v in self.llm.state_dict().items()
            if k.endswith(".lora_A") or k.endswith(".lora_B")
        }

    def load_lora_state_dict(self, sd: dict[str, torch.Tensor]) -> tuple[list[str], list[str]]:
        missing, unexpected = self.llm.load_state_dict(sd, strict=False)
        missing_lora = [k for k in missing if k.endswith(".lora_A") or k.endswith(".lora_B")]
        return missing_lora, unexpected

    def merge_lora_weights(self) -> int:
        """Bake LoRA adapters back into standard nn.Linear layers (for single-file HF/MNN export)."""
        merged_count = 0
        for name, mod in list(self.llm.named_modules()):
            if isinstance(mod, LoRALinear):
                leaf = name.split(".")[-1]
                parent_path = name.rsplit(".", 1)[0] if "." in name else ""
                parent = self.llm.get_submodule(parent_path) if parent_path else self.llm
                setattr(parent, leaf, mod.merged_linear())
                merged_count += 1
        self.llm_lora_r = 0
        return merged_count

    def enable_gradient_checkpointing(self) -> None:
        self.llm.config.use_cache = False
        self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(self.vision, "gradient_checkpointing_enable"):
            self.vision.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def set_stage(self, stage: str = "v1", unfreeze_vision_layers: int = 2) -> None:
        if stage == "v1":
            for p in self.vision.parameters():
                p.requires_grad = False
            for p in self.llm.parameters():
                p.requires_grad = False
            for p in self.projector.parameters():
                p.requires_grad = True
        elif stage in ("v2", "v3", "v1_0", "v1_0_lora"):
            if unfreeze_vision_layers < 0:
                # Full vision tower unfreeze (all 12 layers + embeddings + post_layernorm; keep unused pooling head frozen)
                for p in self.vision.parameters():
                    p.requires_grad = True
                if hasattr(self.vision, "head") and self.vision.head is not None:
                    for p in self.vision.head.parameters():
                        p.requires_grad = False
            else:
                for p in self.vision.parameters():
                    p.requires_grad = False
                if unfreeze_vision_layers > 0:
                    vcore = getattr(self.vision, "vision_model", self.vision)
                    for layer in vcore.encoder.layers[-unfreeze_vision_layers:]:
                        for p in layer.parameters():
                            p.requires_grad = True
                    post_ln = getattr(vcore, "post_layernorm", None)
                    if post_ln is not None:
                        for p in post_ln.parameters():
                            p.requires_grad = True
            for p in self.projector.parameters():
                p.requires_grad = True
            if stage == "v1_0_lora" or self.llm_lora_r > 0:
                # Freeze base LLM 100%; train ONLY LoRA adapters (pure text stays bit-exact lossless)
                for name, p in self.llm.named_parameters():
                    p.requires_grad = name.endswith(".lora_A") or name.endswith(".lora_B")
            else:
                for p in self.llm.parameters():
                    p.requires_grad = True
        else:
            raise ValueError(f"Unknown VLM stage: {stage}")

    def encode_images(
        self,
        pixel_values: torch.Tensor,
        pixel_attention_mask: torch.Tensor,
        spatial_shapes: torch.Tensor,
    ) -> list[torch.Tensor]:
        out = self.vision(
            pixel_values=pixel_values,
            pixel_attention_mask=pixel_attention_mask,
            spatial_shapes=spatial_shapes,
        )
        return self.projector(out.last_hidden_state, spatial_shapes)

    def encode_anyres_buckets(self, anyres_batch: dict, device: torch.device) -> dict[int, torch.Tensor]:
        """Encode bucketed NaFlex-AnyRes tiles and reassemble per-sample visual token sequences."""
        total_tiles = int(anyres_batch["total_tiles"])
        if total_tiles == 0:
            return {}
        flat_vis: list[Optional[torch.Tensor]] = [None] * total_tiles
        vis_dtype = next(self.vision.parameters()).dtype
        nb = device.type == "cuda"
        for b in anyres_batch["buckets"]:
            pv = b["pixel_values"].to(device=device, dtype=vis_dtype, non_blocking=nb)
            pam = b["pixel_attention_mask"].to(device=device, non_blocking=nb)
            ss = b["spatial_shapes"].to(device=device, non_blocking=nb)
            enc = self.encode_images(pv, pam, ss)
            for idx, feat in zip(b["order"], enc):
                flat_vis[idx] = feat

        vis_map: dict[int, torch.Tensor] = {}
        sep = self.projector.tile_sep
        cursor = 0
        for sample_i, cnt in enumerate(anyres_batch["tile_counts"]):
            if cnt <= 0:
                continue
            tiles_i = flat_vis[cursor : cursor + cnt]
            cursor += cnt
            if cnt == 1 or sep is None:
                vis_map[sample_i] = torch.cat(tiles_i, dim=0)
            else:
                sep_tok = sep.to(dtype=tiles_i[0].dtype, device=tiles_i[0].device).unsqueeze(0)
                pieces: list[torch.Tensor] = []
                for k, t_feat in enumerate(tiles_i):
                    if k > 0:
                        pieces.append(sep_tok)
                    pieces.append(t_feat)
                vis_map[sample_i] = torch.cat(pieces, dim=0)
        return vis_map

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_attention_mask: Optional[torch.Tensor] = None,
        spatial_shapes: Optional[torch.Tensor] = None,
        has_image: Optional[torch.Tensor] = None,
        anyres_batch: Optional[dict] = None,
    ):
        """Mixed multimodal + pure-text batch forward with single-frame or NaFlex-AnyRes tokens."""
        B = input_ids.shape[0]
        device = input_ids.device
        embed_fn = self.llm.get_input_embeddings()
        txt_embeds = embed_fn(input_ids)
        dtype = txt_embeds.dtype

        if anyres_batch is not None:
            vis_map = {k: v.to(dtype=dtype) for k, v in self.encode_anyres_buckets(anyres_batch, device).items()}
        elif pixel_values is None:
            out = self.llm(inputs_embeds=txt_embeds, attention_mask=attention_mask, labels=labels, use_cache=False)
            return out.logits, out.loss
        elif has_image is not None and not bool(has_image.all().item()):
            img_idx = torch.nonzero(has_image, as_tuple=False).squeeze(-1)
            vis_map = {}
            if img_idx.numel() > 0:
                vis_list = self.encode_images(
                    pixel_values[img_idx],
                    pixel_attention_mask[img_idx],
                    spatial_shapes[img_idx],
                )
                for pos_i, vi in zip(img_idx.tolist(), vis_list):
                    vis_map[pos_i] = vi.to(dtype=dtype)
        else:
            vis_list = self.encode_images(pixel_values, pixel_attention_mask, spatial_shapes)
            vis_map = {i: v.to(dtype=dtype) for i, v in enumerate(vis_list)}

        seq_embeds: list[torch.Tensor] = []
        seq_masks: list[torch.Tensor] = []
        seq_labels: list[torch.Tensor] = []
        max_len = 0

        for i in range(B):
            valid_t = int(attention_mask[i].sum().item())
            te = txt_embeds[i, :valid_t]
            tm = attention_mask[i, :valid_t]
            tl = labels[i, :valid_t] if labels is not None else None

            if i in vis_map:
                ve = vis_map[i]
                nv = ve.shape[0]
                e = torch.cat([ve, te], dim=0)
                m = torch.cat([torch.ones(nv, dtype=tm.dtype, device=device), tm], dim=0)
                if tl is not None:
                    l = torch.cat([torch.full((nv,), -100, dtype=tl.dtype, device=device), tl], dim=0)
            else:
                e, m, l = te, tm, tl

            seq_embeds.append(e)
            seq_masks.append(m)
            if labels is not None:
                seq_labels.append(l)
            if e.shape[0] > max_len:
                max_len = e.shape[0]

        # Pad to multiple of 8 for Tensor Core efficiency
        max_len = ((max_len + 7) // 8) * 8
        D = txt_embeds.shape[-1]
        batch_embeds = torch.zeros((B, max_len, D), dtype=dtype, device=device)
        batch_masks = torch.zeros((B, max_len), dtype=attention_mask.dtype, device=device)
        batch_labels = torch.full((B, max_len), -100, dtype=torch.long, device=device) if labels is not None else None

        for i in range(B):
            n = seq_embeds[i].shape[0]
            batch_embeds[i, :n] = seq_embeds[i]
            batch_masks[i, :n] = seq_masks[i]
            if batch_labels is not None:
                batch_labels[i, :n] = seq_labels[i]

        out = self.llm(
            inputs_embeds=batch_embeds,
            attention_mask=batch_masks,
            labels=batch_labels,
            use_cache=False,
        )
        return out.logits, out.loss

    def export_checkpoint_payload(
        self,
        stage: str,
        extra: Optional[dict] = None,
        export_dtype: torch.dtype = torch.bfloat16,
    ) -> dict:
        """Export weights in `export_dtype` (`bf16` for inference, `float32` for lossless resume)."""
        payload = {
            "arch": "Pocket03BVLM",
            "stage": stage,
            "llm_model_id": self.llm_model_id,
            "vision_model_id": self.vision_model_id,
            "scale_factor": self.scale_factor,
            "use_image_newline": self.use_image_newline,
            "projector": {k: v.detach().to(export_dtype).cpu() for k, v in self.projector.state_dict().items()},
        }
        if stage in ("v2", "v3", "v1_0", "v1_0_lora"):
            if self.llm_lora_r > 0:
                payload["llm_lora_r"] = self.llm_lora_r
                payload["llm_lora_alpha"] = self.llm_lora_alpha
                payload["llm_lora"] = self.lora_state_dict(export_dtype=export_dtype)
            else:
                payload["llm"] = {k: v.detach().to(export_dtype).cpu() for k, v in self.llm.state_dict().items()}
            vis_unfrozen = {
                k: p.detach().to(export_dtype).cpu()
                for k, p in self.vision.named_parameters()
                if p.requires_grad
            }
            if vis_unfrozen:
                payload["vision_unfrozen"] = vis_unfrozen
        if extra:
            payload.update(extra)
        return payload

    def count_trainable(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return trainable, total
