"""Face mesh landmarks from holistic JSON / NPY; optional 7-channel motion tensor."""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from .blend_io import nearest_index
from .landmark_kinematics import assemble_xyz_visibility_accel

# One parse per JSON file per process (keyed by realpath + K). Avoids json.load on every window.
_FACE_LM_JSON_CACHE: Dict[Tuple[str, int], Tuple[List[int], np.ndarray]] = {}
_FACE_LM_NPY_CACHE: Dict[Tuple[str, int], np.ndarray] = {}


def _cache_key_for_path(path: str, k: int) -> Tuple[str, int]:
    return (os.path.normcase(os.path.realpath(path)), int(k))


def _parse_face_landmark_json_to_lookup(
    path: str, K: int
) -> Optional[Tuple[List[int], np.ndarray]]:
    """Read one JSON file and build ``(frame_indices, arr[L,K,4])`` or None if unusable."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        frames_data = json_to_frame_entries(data)
        if not frames_data:
            return None
        frames_data = sorted(frames_data, key=lambda x: x.get("frame_index", 0))
        fis = []
        rows = []
        for fr in frames_data:
            fi = int(fr.get("frame_index", len(fis)))
            fis.append(fi)
            lm = fr.get("face_landmarks")
            rows.append(face_lm_list_to_xyz_vis(lm, K))
        arr = np.stack(rows, axis=0)
        return fis, arr
    except Exception:
        return None


def json_to_frame_entries(data):
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("frames"), list):
        return data["frames"]
    return None


def face_lm_list_to_xyz_vis(lm_list, K: int) -> np.ndarray:
    """``(K, 4)`` columns x, y, z, visibility."""
    if not lm_list:
        return np.zeros((K, 4), dtype=np.float32)
    pts = []
    for p in lm_list:
        if not isinstance(p, dict):
            return np.zeros((K, 4), dtype=np.float32)
        pts.append(
            [
                float(p.get("x", 0.0)),
                float(p.get("y", 0.0)),
                float(p.get("z", 0.0)),
                float(p.get("visibility", 1.0)),
            ]
        )
    fa = np.array(pts, dtype=np.float32)
    if fa.shape[0] < K:
        pad = np.zeros((K - fa.shape[0], 4), dtype=np.float32)
        fa = np.vstack([fa, pad])
    else:
        fa = fa[:K, :]
    return fa


def load_landmark_json_lookup(
    search_roots: List[str], K: int
) -> Optional[Tuple[List[int], np.ndarray]]:
    """
    Returns ``(frame_indices, arr)`` with ``arr`` shape ``(L, K, 4)`` (xyz + visibility).

    Parsed JSON is cached per ``(realpath(file), K)`` for the whole process so sliding windows
    do not call ``json.load`` repeatedly on the same holistic export.
    """
    for seg_dir in search_roots:
        json_names = [
            "segment_landmarks.json",
            "holistic_landmarks.json",
            "face_landmarks_blendshapes.json",
        ]
        for name in json_names:
            p = os.path.join(seg_dir, name)
            if not os.path.isfile(p):
                continue
            key = _cache_key_for_path(p, K)
            if key in _FACE_LM_JSON_CACHE:
                return _FACE_LM_JSON_CACHE[key]
            out = _parse_face_landmark_json_to_lookup(p, K)
            if out is not None:
                _FACE_LM_JSON_CACHE[key] = out
                return out
        try:
            for fn in sorted(os.listdir(seg_dir)):
                if not fn.endswith("_landmarks.json"):
                    continue
                p = os.path.join(seg_dir, fn)
                if not os.path.isfile(p):
                    continue
                key = _cache_key_for_path(p, K)
                if key in _FACE_LM_JSON_CACHE:
                    return _FACE_LM_JSON_CACHE[key]
                out = _parse_face_landmark_json_to_lookup(p, K)
                if out is not None:
                    _FACE_LM_JSON_CACHE[key] = out
                    return out
        except Exception:
            continue
    return None


def gather_xyz_vis_from_json_lookup(
    lookup: Tuple[List[int], np.ndarray],
    frame_indices: List[int],
) -> np.ndarray:
    """``(T, K, 4)`` aligned to window ``frame_indices``."""
    fis, mat = lookup
    order = np.argsort(np.asarray(fis))
    sorted_fis = [fis[i] for i in order]
    mat_s = mat[order]
    rows = []
    for fi in frame_indices:
        j = nearest_index(sorted_fis, int(fi))
        rows.append(mat_s[j])
    return np.stack(rows, axis=0).astype(np.float32)


def xyz_vis_window_to_motion_tensor(
    t_k_4: np.ndarray, motion_channels: int
) -> np.ndarray:
    """``(T, K, 4)`` -> ``(3 or 7, T, K)`` for the model."""
    if motion_channels == 3:
        return np.transpose(t_k_4[:, :, :3], (2, 0, 1)).astype(np.float32)
    if motion_channels == 7:
        xyz = t_k_4[:, :, :3].astype(np.float32)
        vis = t_k_4[:, :, 3].astype(np.float32)
        full = assemble_xyz_visibility_accel(xyz, vis, accel=None)
        return np.transpose(full, (2, 0, 1)).astype(np.float32)
    raise ValueError(f"motion_channels must be 3 or 7, got {motion_channels}")


def load_landmark_npy_matrix(
    search_roots: List[str], K: int
) -> Optional[np.ndarray]:
    """``(L, K, 3)`` positions only. Cached per ``(realpath, K)`` like JSON."""
    for seg_dir in search_roots:
        for name in ("landmark_2d.npy", "face_landmarks_xyz.npy"):
            p = os.path.join(seg_dir, name)
            if not os.path.isfile(p):
                continue
            key = _cache_key_for_path(p, K)
            if key in _FACE_LM_NPY_CACHE:
                return _FACE_LM_NPY_CACHE[key]
            try:
                arr = np.load(p)
                if arr.ndim == 2 and arr.shape[1] % 3 == 0:
                    Kf = arr.shape[1] // 3
                    arr = arr.reshape(arr.shape[0], Kf, 3)
                elif arr.ndim == 2 and arr.shape[1] % 2 == 0:
                    Kf = arr.shape[1] // 2
                    xy = arr.reshape(arr.shape[0], Kf, 2)
                    z = np.zeros((xy.shape[0], Kf, 1), dtype=np.float32)
                    arr = np.concatenate([xy.astype(np.float32), z], axis=-1)
                if arr.ndim != 3 or arr.shape[-1] != 3:
                    continue
                arr = arr[:, :K, :]
                if arr.shape[1] < K:
                    pad = np.zeros(
                        (arr.shape[0], K - arr.shape[1], 3), dtype=np.float32
                    )
                    arr = np.concatenate([arr, pad], axis=1)
                arr = arr.astype(np.float32)
                _FACE_LM_NPY_CACHE[key] = arr
                return arr
            except Exception:
                continue
    return None


def gather_landmark_npy_rows(
    mat: np.ndarray,
    full_path_indices: List[int],
    full_list_len: int,
    K: int,
) -> np.ndarray:
    """``(T, K, 3)``."""
    L = mat.shape[0]
    rows = []
    for pidx in full_path_indices:
        if L == full_list_len:
            r = min(pidx, L - 1)
        else:
            if full_list_len <= 1:
                r = 0
            else:
                r = int(round(pidx * (L - 1) / max(full_list_len - 1, 1)))
                r = max(0, min(r, L - 1))
        rows.append(mat[r])
    return np.stack(rows, axis=0).astype(np.float32)


def npy_xyz_to_xyz_vis(t_k_3: np.ndarray) -> np.ndarray:
    """Append visibility=1: ``(T, K, 3)`` -> ``(T, K, 4)``."""
    t, k, _ = t_k_3.shape
    vis = np.ones((t, k, 1), dtype=np.float32)
    return np.concatenate([t_k_3.astype(np.float32), vis], axis=-1)


def build_face_landmark_tensor_for_window(
    search_roots: List[str],
    frame_indices: List[int],
    full_path_indices: List[int],
    full_list_len: int,
    T: int,
    K: int,
    motion_channels: int,
) -> np.ndarray:
    """
    Returns ``(motion_channels, T, K)`` (3 or 7). Falls back to zeros if no source.
    """
    lm_json = load_landmark_json_lookup(search_roots, K)
    if lm_json is not None:
        t_k_4 = gather_xyz_vis_from_json_lookup(lm_json, frame_indices)
        return xyz_vis_window_to_motion_tensor(t_k_4, motion_channels)

    mat = load_landmark_npy_matrix(search_roots, K)
    if mat is not None:
        t_k_3 = gather_landmark_npy_rows(
            mat, full_path_indices, full_list_len, K
        )
        t_k_4 = npy_xyz_to_xyz_vis(t_k_3)
        return xyz_vis_window_to_motion_tensor(t_k_4, motion_channels)

    C = 7 if motion_channels == 7 else 3
    return np.zeros((C, T, K), dtype=np.float32)
