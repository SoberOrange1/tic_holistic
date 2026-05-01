"""
Body (pose) data for multi-stream training: load MediaPipe pose from holistic JSON output.

This module is the **body** counterpart to :mod:`holistic.data.dataset` (which owns the
:class:`~holistic.data.dataset.TicThreeStreamSegmentDataset` and calls into here for the
body stream). It is **not** a separate ``torch.utils.data.Dataset`` subclass—only I/O and
tensor layout helpers.

Holistic output (e.g. ``<participant>_<video>_landmarks.json``) is a **list** of per-frame dicts.
Each dict has ``frame_index`` and ``pose_landmarks``: a list of **33** objects
``{x, y, z, visibility}`` — **list index = joint id** (no ``id`` field), matching
MediaPipe Pose topology used in ``youtube_body/motion_vit_processor``.
"""
from __future__ import annotations

import json
import os
from typing import List, Optional, Tuple

import numpy as np

POSE_NUM_JOINTS = 33


def find_holistic_landmarks_json(video_session_dir: str) -> Optional[str]:
    """
    Find a ``*_landmarks.json`` file under the video session folder (sibling of ``cropped_faces``).
    """
    if not os.path.isdir(video_session_dir):
        return None
    for name in sorted(os.listdir(video_session_dir)):
        if not name.endswith("_landmarks.json"):
            continue
        p = os.path.join(video_session_dir, name)
        if os.path.isfile(p):
            return p
    return None


def _pose_list_to_matrix(pose_landmarks: object) -> np.ndarray:
    """``(33, 4)`` float32 — columns x, y, z, visibility; zeros if missing."""
    out = np.zeros((POSE_NUM_JOINTS, 4), dtype=np.float32)
    if not pose_landmarks or not isinstance(pose_landmarks, list):
        return out
    for i, p in enumerate(pose_landmarks[:POSE_NUM_JOINTS]):
        if not isinstance(p, dict):
            continue
        out[i, 0] = float(p.get("x", 0.0))
        out[i, 1] = float(p.get("y", 0.0))
        out[i, 2] = float(p.get("z", 0.0))
        out[i, 3] = float(p.get("visibility", 0.0))
    return out


def load_pose_timeseries_from_holistic_json(
    json_path: str,
) -> Tuple[List[int], np.ndarray]:
    """
    Returns:
        fis: sorted ``frame_index`` values, length L.
        pose: ``(L, 33, 4)`` array (x, y, z, visibility) per frame row.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list at {json_path!r}")
    rows: List[Tuple[int, np.ndarray]] = []
    for fr in data:
        if not isinstance(fr, dict):
            continue
        fi = int(fr.get("frame_index", len(rows)))
        mat = _pose_list_to_matrix(fr.get("pose_landmarks"))
        rows.append((fi, mat))
    rows.sort(key=lambda x: x[0])
    fis = [r[0] for r in rows]
    pose = np.stack([r[1] for r in rows], axis=0).astype(np.float32)
    return fis, pose


def _nearest_index(sorted_vals: List[int], q: int) -> int:
    import bisect

    if not sorted_vals:
        return 0
    pos = bisect.bisect_left(sorted_vals, q)
    candidates: List[int] = []
    if pos < len(sorted_vals):
        candidates.append(pos)
    if pos > 0:
        candidates.append(pos - 1)
    if not candidates:
        return 0
    return int(min(candidates, key=lambda i: abs(sorted_vals[i] - q)))


def gather_pose_for_frame_indices(
    sorted_fis: List[int],
    pose_l_33_4: np.ndarray,
    frame_indices: List[int],
) -> np.ndarray:
    """
    Align pose rows to window ``frame_indices`` via nearest ``frame_index`` in JSON.

    Returns:
        ``(T, 33, 4)`` float32.
    """
    order = np.argsort(np.asarray(sorted_fis))
    sorted_fis_arr = [sorted_fis[i] for i in order]
    mat_s = pose_l_33_4[order]
    out: List[np.ndarray] = []
    for fi in frame_indices:
        j = _nearest_index(sorted_fis_arr, int(fi))
        out.append(mat_s[j].astype(np.float32))
    return np.stack(out, axis=0)


def body_tensor_xyz_or_7ch(
    pose_t_33_4: np.ndarray,
    motion_channels: int,
) -> np.ndarray:
    """
    Build model input layout ``[C, T, 33]`` (same convention as face ``[C, T, N]``).

    Args:
        pose_t_33_4: ``(T, 33, 4)`` x, y, z, visibility.
        motion_channels: ``3`` = xyz only; ``7`` = [x,y,z, visibility, ax,ay,az] (body trainer order).

    Returns:
        ``(C, T, 33)`` float32.
    """
    from holistic.data.utils.landmark_kinematics import assemble_xyz_visibility_accel

    xyz = pose_t_33_4[:, :, :3].astype(np.float32)
    vis = pose_t_33_4[:, :, 3].astype(np.float32)
    if motion_channels == 3:
        return np.transpose(xyz, (2, 0, 1))
    if motion_channels == 7:
        full = assemble_xyz_visibility_accel(xyz, vis, accel=None)
        return np.transpose(full, (2, 0, 1))
    raise ValueError(f"motion_channels must be 3 or 7, got {motion_channels}")
