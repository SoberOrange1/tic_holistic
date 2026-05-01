"""
Map timm ViT ``forward_features`` token sequences to per-frame embeddings.

MotionPatches rasterizes ``[B, C, T, W]`` with **time on the image height** and kinematic
chains on the width, so patch rows are coarse temporal bins; we pool across the width
(chain) axis then **linearly interpolate** to the window length ``target_t``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _unwrap_timm_vit_for_spatial_attrs(motion_encoder: nn.Module) -> nn.Module:
    """
    PEFT ``get_peft_model`` wraps the timm ViT; ``patch_embed`` / ``img_size`` live on the inner module.
    """
    seen: set[int] = set()
    cur: nn.Module = motion_encoder
    while id(cur) not in seen:
        seen.add(id(cur))
        if hasattr(cur, "patch_embed"):
            return cur
        nxt = getattr(cur, "base_model", None)
        if not isinstance(nxt, nn.Module):
            break
        inner = getattr(nxt, "model", None)
        cur = inner if isinstance(inner, nn.Module) else nxt
    return motion_encoder


def timm_vit_tokens_to_per_frame(
    motion_encoder: nn.Module,
    tokens: torch.Tensor,
    target_t: int,
) -> torch.Tensor:
    """
    Args:
        motion_encoder: timm ViT with ``patch_embed`` (and optional ``cls_token``).
        tokens: Output of ``forward_features``, ``(B, L, D)`` or already ``(B, D)``.
        target_t: Desired time length (window ``T``).

    Returns:
        Tensor of shape ``(B, D, target_t)``.
    """
    if target_t < 1:
        raise ValueError(f"target_t must be >= 1, got {target_t}")

    if tokens.dim() == 2:
        return tokens.unsqueeze(-1).expand(-1, -1, target_t)

    if tokens.dim() != 3:
        raise ValueError(f"Expected tokens (B,L,D) or (B,D), got {tuple(tokens.shape)}")

    B, L, D = tokens.shape
    m = _unwrap_timm_vit_for_spatial_attrs(motion_encoder)
    num_prefix = int(getattr(m, "num_prefix_tokens", -1))
    if num_prefix < 0:
        num_prefix = 1 if getattr(m, "cls_token", None) is not None else 0

    patch_tokens = tokens[:, num_prefix:, :]
    n_patch = patch_tokens.shape[1]

    pe = m.patch_embed
    if hasattr(pe, "grid_size") and pe.grid_size is not None:
        gh, gw = int(pe.grid_size[0]), int(pe.grid_size[1])
    else:
        img_size = getattr(m, "img_size", None)
        if img_size is None:
            raise ValueError(
                "Cannot infer patch grid: motion_encoder has no patch_embed.grid_size or img_size"
            )
        psize = pe.patch_size
        if isinstance(psize, int):
            ph, pw = psize, psize
        else:
            ph, pw = int(psize[0]), int(psize[1])
        if isinstance(img_size, int):
            ih, iw = img_size, img_size
        else:
            ih, iw = int(img_size[0]), int(img_size[1])
        gh, gw = ih // ph, iw // pw

    if gh * gw != n_patch:
        raise ValueError(
            f"Patch grid mismatch: grid_size ({gh}, {gw}) -> {gh*gw} patches, "
            f"but forward_features has {n_patch} patch tokens (L={L}, num_prefix={num_prefix})."
        )

    x = patch_tokens.reshape(B, gh, gw, D).mean(dim=2)
    x = x.transpose(1, 2)
    if gh == target_t:
        return x
    return F.interpolate(x, size=target_t, mode="linear", align_corners=False)
