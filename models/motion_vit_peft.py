"""
PEFT LoRA on timm ViT backbones used by MotionPatches face/body encoders.

Aligned with ``youtube_body/motion_vit_processor/motion_patches_trainer.MotionPatchesTicClassifierWithLoRA``:
``get_peft_model`` on the timm model, ``target_modules`` default ``qkv`` and ``proj`` (attention),
``TaskType.FEATURE_EXTRACTION``, which freezes pretrained weights and trains adapter matrices only.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch.nn as nn

try:
    from peft import LoraConfig, TaskType, get_peft_model
except ImportError:  # pragma: no cover
    LoraConfig = None  # type: ignore[misc, assignment]
    TaskType = None  # type: ignore[misc, assignment]
    get_peft_model = None  # type: ignore[misc, assignment]


def apply_lora_to_timm_vit(
    backbone: nn.Module,
    *,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    target_modules: Optional[Sequence[str]] = None,
) -> nn.Module:
    """
    Wrap ``backbone`` with PEFT LoRA. Base weights stay frozen; only LoRA params train.

    Args:
        backbone: timm ViT from ``timm.create_model(..., num_classes=0)``.
        lora_r: LoRA rank; must be >= 1.
        lora_alpha: LoRA scaling (typ. multiple of ``lora_r``).
        lora_dropout: Dropout on LoRA paths.
        target_modules: Submodule name suffixes to attach LoRA (default ``qkv``, ``proj``).
    """
    if lora_r < 1:
        raise ValueError(f"lora_r must be >= 1, got {lora_r}")
    if get_peft_model is None or LoraConfig is None or TaskType is None:
        raise ImportError(
            "MotionPatches ViT LoRA requires the ``peft`` package. Install with: pip install peft"
        )
    mods = list(target_modules) if target_modules is not None else ["qkv", "proj"]
    cfg = LoraConfig(
        r=int(lora_r),
        lora_alpha=int(lora_alpha),
        target_modules=mods,
        lora_dropout=float(lora_dropout),
        bias="none",
        task_type=TaskType.FEATURE_EXTRACTION,
    )
    return get_peft_model(backbone, cfg)
