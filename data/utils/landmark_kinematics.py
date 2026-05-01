"""
Landmark kinematics helpers kept outside ``dataset.py`` for reuse and tests.

Body MotionPatches (``youtube_body/motion_vit_processor``):
  * ``MotionPatchesEncoder`` uses only xyz (norm of positions per chain).
  * ``EnhancedMotionPatchesEncoder`` uses **7 channels** per joint:
    ``[x, y, z, visibility, ax, ay, az]`` — see ``apply_enhanced_patches`` in
    ``motion_encoder.py``. Each channel is rasterized into the motion image separately.
  * In ``motion_patches_trainer.TicMotionPatchesDataset._extract_frame_features``,
    ``ax, ay, az`` are read from **JSON keys** on each landmark when the upstream
    exporter provides them; they are **not** computed inside the encoder.

Face MediaPipe JSON usually has ``x, y, z, visibility`` only. To build the same 7-D layout,
call :func:`assemble_xyz_visibility_accel` after loading xyz + visibility, using
:func:`per_joint_acceleration` on ``(T, K, 3)`` positions (or pass precomputed accel).
"""
from __future__ import annotations

import numpy as np


def per_joint_acceleration(xyz: np.ndarray) -> np.ndarray:
    """
    Second temporal difference per joint (discrete acceleration proxy).

    Args:
        xyz: Positions ``(T, K, 3)``, float.

    Returns:
        Same shape; interior frames use ``x[t+1] - 2*x[t] + x[t-1]``; first/last row zero.
    """
    xyz = np.asarray(xyz, dtype=np.float32)
    out = np.zeros_like(xyz, dtype=np.float32)
    t = xyz.shape[0]
    if t < 3:
        return out
    out[1:-1] = xyz[2:] - 2.0 * xyz[1:-1] + xyz[:-2]
    return out


def assemble_xyz_visibility_accel(
    xyz: np.ndarray,
    visibility: np.ndarray,
    accel: np.ndarray | None = None,
) -> np.ndarray:
    """
    Stack features in **body trainer order**: ``[x, y, z, visibility, ax, ay, az]``.

    Args:
        xyz: ``(T, K, 3)``.
        visibility: ``(T, K)`` or ``(T, K, 1)``.
        accel: ``(T, K, 3)``; if None, computed via :func:`per_joint_acceleration`.

    Returns:
        ``(T, K, 7)`` float32.
    """
    xyz = np.asarray(xyz, dtype=np.float32)
    t, k, _ = xyz.shape
    vis = np.asarray(visibility, dtype=np.float32)
    if vis.ndim == 3 and vis.shape[-1] == 1:
        vis = vis[..., 0]
    if vis.shape != (t, k):
        raise ValueError(f"visibility shape {vis.shape} != ({t}, {k})")
    if accel is None:
        accel = per_joint_acceleration(xyz)
    else:
        accel = np.asarray(accel, dtype=np.float32)
        if accel.shape != (t, k, 3):
            raise ValueError(f"accel shape {accel.shape} != {(t, k, 3)}")
    return np.concatenate(
        [xyz, vis[..., None], accel],
        axis=-1,
    )
