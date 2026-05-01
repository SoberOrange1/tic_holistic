"""
Face-landmark encoder using MotionPatches-style kinematic chains + ViT (timm).

Aligned with ``youtube_body`` MotionPatches: ``motion_in_chans=1`` uses xyz norm per chain;
``motion_in_chans=7`` uses seven rasterized channels (x, y, z, visibility, ax, ay, az).
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from holistic.models.motion_vit_peft import apply_lora_to_timm_vit
from holistic.models.motion_vit_temporal import timm_vit_tokens_to_per_frame

try:
    import timm
except ImportError as e:  # pragma: no cover
    timm = None
    _TIMM_IMPORT_ERROR = e
else:
    _TIMM_IMPORT_ERROR = None

DEFAULT_FACE_KINEMATIC_CHAINS: List[List[int]] = [
    [33, 246, 161, 160, 159, 158, 157, 173],
    [263, 466, 388, 387, 386, 385, 384, 398],
    [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291],
    [70, 63, 105, 66, 107, 55, 65],
    [300, 293, 334, 296, 336, 285, 295],
]


def _validate_chains(chains: Sequence[Sequence[int]], num_landmarks: int) -> None:
    for ci, chain in enumerate(chains):
        for ji, idx in enumerate(chain):
            if idx < 0 or idx >= num_landmarks:
                raise ValueError(
                    f"kinematic_chains[{ci}][{ji}] = {idx} out of range for num_landmarks={num_landmarks}"
                )


class FaceMotionPatchesEncoder(nn.Module):
    """
    Args:
        motion_in_chans: ``1`` = single motion image from xyz norms; ``7`` = enhanced multi-channel ViT.
    """

    def __init__(
        self,
        num_landmarks: int = 468,
        kinematic_chains: Optional[Sequence[Sequence[int]]] = None,
        patch_size: int = 16,
        max_frames: int = 32,
        model_name: str = "vit_base_patch16_224.augreg_in21k",
        pretrained: bool = True,
        trainable: bool = True,
        motion_in_chans: int = 7,
        use_lora: bool = False,
        lora_r: int = 8,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        lora_target_modules: Optional[Sequence[str]] = None,
    ):
        super().__init__()
        if timm is None:
            raise ImportError(
                "FaceMotionPatchesEncoder requires the ``timm`` package. "
                "Install with: pip install timm"
            ) from _TIMM_IMPORT_ERROR

        if kinematic_chains is None or len(kinematic_chains) == 0:
            chains = [list(c) for c in DEFAULT_FACE_KINEMATIC_CHAINS]
        else:
            chains = [list(c) for c in kinematic_chains]
        _validate_chains(chains, num_landmarks)

        self.num_landmarks = int(num_landmarks)
        self.kinematic_chains = chains
        self.patch_size = int(patch_size)
        self.num_patches = len(chains)
        self.max_frames = int(max_frames)
        self.motion_in_chans = int(motion_in_chans)
        if self.motion_in_chans not in (1, 7):
            raise ValueError("motion_in_chans must be 1 or 7")

        img_height = self.max_frames
        img_width = self.patch_size * self.num_patches

        self.motion_encoder = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
            img_size=(img_height, img_width),
            in_chans=self.motion_in_chans,
        )

        self.use_lora = bool(use_lora)
        if self.use_lora:
            self.motion_encoder = apply_lora_to_timm_vit(
                self.motion_encoder,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=lora_target_modules,
            )
        else:
            for p in self.motion_encoder.parameters():
                p.requires_grad = trainable

        self.feature_dim = int(self.motion_encoder.num_features)
        self._feat_dim = self.feature_dim

    def _chain_patch_from_scalar(
        self, scalar_jt: torch.Tensor, frames: int
    ) -> torch.Tensor:
        b, t, _ = scalar_jt.shape
        x = scalar_jt.permute(0, 2, 1)
        x = F.interpolate(
            x.unsqueeze(1),
            size=(self.patch_size, frames),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        return x.permute(0, 2, 1)

    def apply_basic_motion_image(self, x: torch.Tensor) -> torch.Tensor:
        """``[B, T, L, C]``, C>=3 -> ``[B, 1, T, W]``."""
        batch_size, frames, landmarks, _ = x.shape
        if landmarks < self.num_landmarks:
            raise ValueError(
                f"Input has L={landmarks} but encoder expects num_landmarks={self.num_landmarks}"
            )
        motion = x[:, :, : self.num_landmarks, :3]
        patches: List[torch.Tensor] = []
        for chain in self.kinematic_chains:
            if all(j < landmarks for j in chain):
                chain_joints = motion[:, :, chain, :]
                chain_motion = torch.norm(chain_joints, dim=-1)
                patches.append(self._chain_patch_from_scalar(chain_motion, frames))
            else:
                patches.append(
                    torch.zeros(
                        batch_size,
                        frames,
                        self.patch_size,
                        device=x.device,
                        dtype=x.dtype,
                    )
                )
        return torch.cat(patches, dim=-1).unsqueeze(1)

    def apply_enhanced_motion_image(self, x: torch.Tensor) -> torch.Tensor:
        """``[B, T, L, 7]`` -> ``[B, 7, T, W]``."""
        b, frames, landmarks, feat_dim = x.shape
        if feat_dim < 7:
            raise ValueError(f"Enhanced mode needs C>=7, got {feat_dim}")
        if landmarks < self.num_landmarks:
            raise ValueError(
                f"Input has L={landmarks} but encoder expects num_landmarks={self.num_landmarks}"
            )
        x = x[:, :, : self.num_landmarks, :7]
        all_ch: List[torch.Tensor] = []
        for f_idx in range(7):
            feature_data = x[:, :, :, f_idx]
            feature_patches: List[torch.Tensor] = []
            for chain in self.kinematic_chains:
                if all(j < landmarks for j in chain):
                    chain_data = feature_data[:, :, chain]
                    feature_patches.append(
                        self._chain_patch_from_scalar(chain_data, frames)
                    )
                else:
                    feature_patches.append(
                        torch.zeros(
                            b, frames, self.patch_size, device=x.device, dtype=x.dtype
                        )
                    )
            all_ch.append(torch.cat(feature_patches, dim=-1))
        return torch.stack(all_ch, dim=1)

    def _resize_motion_image_to_max_frames(self, motion_image: torch.Tensor) -> torch.Tensor:
        _, _, t, w = motion_image.shape
        if t == self.max_frames:
            return motion_image
        return F.interpolate(
            motion_image,
            size=(self.max_frames, w),
            mode="bilinear",
            align_corners=False,
        )

    def _motion_image(self, x: torch.Tensor) -> torch.Tensor:
        """``[B, T, L, C]`` -> resized motion tensor ``[B, C, T', W]`` with ``T' == max_frames``."""
        if self.motion_in_chans == 1:
            motion_image = self.apply_basic_motion_image(x)
        else:
            motion_image = self.apply_enhanced_motion_image(x)
        return self._resize_motion_image_to_max_frames(motion_image)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: ``[B, T, L, C]`` with ``L >= num_landmarks``. Use ``C >= 7`` when ``motion_in_chans==7``.

        Returns:
            ``[B, feature_dim]`` clip embedding (mean pool over all ViT tokens).
        """
        motion_image = self._motion_image(x)
        features = self.motion_encoder.forward_features(motion_image)
        if features.dim() == 3:
            features = features.mean(dim=1)
        elif features.dim() != 2:
            raise ValueError(f"Unexpected ViT feature shape: {features.shape}")
        return features

    def forward_features_per_frame(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Same as ``forward_features``.

        Returns:
            ``[B, feature_dim, T_m]`` with ``T_m == max_frames`` (internal motion grid height).
            Pool ViT patch tokens along the chain (width) axis, keep coarse time rows, then
            interpolate linearly to ``T_m`` (matches resized motion image).
        """
        motion_image = self._motion_image(x)
        target_t = int(motion_image.shape[2])
        tokens = self.motion_encoder.forward_features(motion_image)
        return timm_vit_tokens_to_per_frame(self.motion_encoder, tokens, target_t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)
