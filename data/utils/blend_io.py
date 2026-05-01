"""Blendshape / blend vector loading from JSON, NPY, or per-frame files."""
from __future__ import annotations

import json
import os
from typing import List, Optional, Tuple

import numpy as np


def nearest_index(sorted_vals: List[int], q: int) -> int:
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


def load_blend_lookup_json(
    search_roots: List[str],
) -> Optional[Tuple[List[int], np.ndarray, int]]:
    for seg_dir in search_roots:
        json_path = os.path.join(seg_dir, "face_landmarks_blendshapes.json")
        if not os.path.isfile(json_path):
            continue
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue
        if "frames" not in data or not isinstance(data["frames"], list):
            continue
        frames_data = sorted(data["frames"], key=lambda x: x.get("frame_index", 0))
        if not frames_data:
            continue
        first = frames_data[0].get("face_blendshapes", {})
        if not first:
            continue
        blend_keys = sorted(first.keys())
        rows = []
        fis = []
        for frame_data in frames_data:
            fi = int(frame_data.get("frame_index", len(fis)))
            fis.append(fi)
            blend_dict = frame_data.get("face_blendshapes", {})
            if blend_dict:
                rows.append([blend_dict.get(k, 0.0) for k in blend_keys])
            else:
                rows.append([0.0] * len(blend_keys))
        arr = np.asarray(rows, dtype=np.float32)
        return fis, arr, arr.shape[1]
    return None


def gather_blend_from_json(
    lookup: Tuple[List[int], np.ndarray, int],
    frame_indices: List[int],
    blend_dim: int,
) -> np.ndarray:
    fis, mat, d_in = lookup
    D = blend_dim
    order = np.argsort(np.asarray(fis))
    sorted_fis = [fis[i] for i in order]
    mat_s = mat[order]
    out_rows = []
    for fi in frame_indices:
        j = nearest_index(sorted_fis, int(fi))
        row = mat_s[j]
        if row.shape[0] < D:
            pad = np.zeros(D - row.shape[0], dtype=np.float32)
            row = np.concatenate([row, pad], axis=0)
        elif row.shape[0] > D:
            row = row[:D]
        out_rows.append(row.astype(np.float32))
    return np.stack(out_rows, axis=0)


def load_blend_vector(file_path: str, blend_dim: int) -> np.ndarray:
    fp = file_path.lower()
    if fp.endswith(".npy"):
        arr = np.load(file_path)
    else:
        arr = np.loadtxt(file_path, delimiter="," if fp.endswith(".csv") else None)
    arr = np.asarray(arr)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    D = blend_dim
    if arr.shape[0] < D:
        pad = np.zeros(D - arr.shape[0], dtype=arr.dtype)
        arr = np.concatenate([arr, pad], axis=0)
    elif arr.shape[0] > D:
        arr = arr[:D]
    return arr.astype(np.float32)


def find_blend_dir(image_dir: str, blend_folder_candidates: Tuple[str, ...]):
    for name in blend_folder_candidates:
        p = os.path.join(image_dir, name)
        if os.path.isdir(p):
            return p
    return None


def try_load_segment_level_blend(
    search_roots: List[str], blend_folder_candidates: Tuple[str, ...]
):
    for seg_dir in search_roots:
        for name in ("blendshapes.npy", "landmarks.npy"):
            p = os.path.join(seg_dir, name)
            if os.path.isfile(p):
                try:
                    return np.load(p)
                except Exception:
                    pass
        bd = find_blend_dir(seg_dir, blend_folder_candidates)
        if bd is not None:
            for name in ("blendshapes.npy", "landmarks.npy"):
                p = os.path.join(bd, name)
                if os.path.isfile(p):
                    try:
                        return np.load(p)
                    except Exception:
                        pass
    return None


def align_blend_rows(
    seg_arr: np.ndarray,
    full_path_indices: List[int],
    full_list_len: int,
    D: int,
) -> np.ndarray:
    L, d2 = seg_arr.shape[0], seg_arr.shape[1]
    if d2 != D:
        if seg_arr.shape[0] == D:
            seg_arr = seg_arr.T
        else:
            if seg_arr.shape[1] > D:
                seg_arr = seg_arr[:, :D]
            else:
                pad = np.zeros(
                    (seg_arr.shape[0], D - seg_arr.shape[1]), dtype=seg_arr.dtype
                )
                seg_arr = np.concatenate([seg_arr, pad], axis=1)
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
        rows.append(seg_arr[r].astype(np.float32))
    return np.stack(rows, axis=0)


def build_blend_for_window(
    search_roots: List[str],
    frame_paths: List[str],
    frame_indices: List[int],
    full_path_indices: List[int],
    full_list_len: int,
    T: int,
    num_all_files: int,
    blend_dim: int,
    blend_exts: Tuple[str, ...],
    blend_folder_candidates: Tuple[str, ...],
) -> np.ndarray:
    D = blend_dim
    lookup = load_blend_lookup_json(search_roots)
    if lookup is not None:
        return gather_blend_from_json(lookup, frame_indices, D)

    seg_level = try_load_segment_level_blend(search_roots, blend_folder_candidates)
    if seg_level is not None:
        seg_arr = np.asarray(seg_level)
        if seg_arr.ndim == 1:
            v = np.asarray(seg_arr, dtype=np.float32).reshape(-1)
            if v.shape[0] < D:
                pad = np.zeros(D - v.shape[0], dtype=np.float32)
                v = np.concatenate([v, pad], axis=0)
            elif v.shape[0] > D:
                v = v[:D]
            return np.tile(v[None, :], (T, 1))
        if seg_arr.ndim == 2:
            return align_blend_rows(seg_arr, full_path_indices, full_list_len, D)

    bdir = None
    for r in search_roots:
        bdir = find_blend_dir(r, blend_folder_candidates)
        if bdir is not None:
            break
    if bdir is not None:
        per_frame = []
        all_blend = sorted(f for f in os.listdir(bdir) if f.lower().endswith(blend_exts))
        for j, fp in enumerate(frame_paths):
            stem = os.path.splitext(os.path.basename(fp))[0]
            cand = None
            for ext in blend_exts:
                q = os.path.join(bdir, stem + ext)
                if os.path.isfile(q):
                    cand = q
                    break
            if cand is None and all_blend:
                jj = min(
                    int(
                        round(
                            full_path_indices[j]
                            * len(all_blend)
                            / max(1, num_all_files)
                        )
                    ),
                    len(all_blend) - 1,
                )
                cand = os.path.join(bdir, all_blend[jj])
            if cand is not None:
                try:
                    per_frame.append(load_blend_vector(cand, D))
                except Exception:
                    per_frame.append(np.zeros(D, dtype=np.float32))
            else:
                per_frame.append(np.zeros(D, dtype=np.float32))
        return (
            np.stack(per_frame, axis=0) if per_frame else np.zeros((T, D), dtype=np.float32)
        )

    return np.zeros((T, D), dtype=np.float32)
