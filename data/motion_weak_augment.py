"""Weak on-the-fly augmentation for face landmark and body pose motion tensors (train only)."""
from __future__ import annotations

from typing import Tuple

import torch
from torch.utils.data import Dataset, Subset


def apply_xyz_noise_to_motion_pair(
    landmark: torch.Tensor,
    body: torch.Tensor,
    noise_std: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Add i.i.d. Gaussian noise to **xyz** (first 3 channels) only.

    Shapes: ``landmark`` ``[C, T, N]``, ``body`` ``[C, T, 33]`` (same layout as the dataset).
    Channels 3+ (visibility, accel, etc.) are left unchanged.
    """
    if noise_std <= 0:
        return landmark, body
    lm = landmark.clone()
    bd = body.clone()
    if lm.shape[0] >= 3:
        lm[:3] = lm[:3] + torch.randn_like(lm[:3], dtype=lm.dtype, device=lm.device) * noise_std
    if bd.shape[0] >= 3:
        bd[:3] = bd[:3] + torch.randn_like(bd[:3], dtype=bd.dtype, device=bd.device) * noise_std
    return lm, bd


class MotionAugmentTrainSubset(Dataset):
    """
    Wraps a train ``Subset`` so each ``__getitem__`` adds weak xyz noise to landmark/body tensors.

    Used when the underlying dataset is shared between train and val (e.g. RAM preload with
    ``mode='train'``) so augmentation must **not** live in the base dataset ``__getitem__``.
    """

    def __init__(self, subset: Subset, noise_std: float):
        if noise_std <= 0:
            raise ValueError("noise_std must be positive for MotionAugmentTrainSubset")
        self.subset = subset
        self.noise_std = float(noise_std)

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, idx: int):
        tup = self.subset[idx]
        # frames, blends, landmarks, labels, group_id, face_valid, body_pose, frame_ix
        lm, bd = apply_xyz_noise_to_motion_pair(tup[2], tup[6], self.noise_std)
        return (tup[0], tup[1], lm, tup[3], tup[4], tup[5], bd, tup[7])


def maybe_motion_augment_train_subset(cfg: dict, train_subset: Subset) -> Dataset:
    """Wrap train subset with weak motion aug when ``cfg['motion_weak_augment']`` is true."""
    if not cfg.get("motion_weak_augment"):
        return train_subset
    std = float(cfg.get("motion_augment_noise_std", 0.005))
    if std <= 0:
        return train_subset
    return MotionAugmentTrainSubset(train_subset, std)
