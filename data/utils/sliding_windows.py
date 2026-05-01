"""Build sliding-window sample lists for holistic and legacy folder layouts."""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

_log_sw = logging.getLogger(__name__)

SampleDict = Dict[str, Any]

_FRAME_STEM_RE = re.compile(r"(?:face_|frame_)(\d+)", re.IGNORECASE)


def parse_frame_index(filename: str) -> Optional[int]:
    m = _FRAME_STEM_RE.search(filename)
    if m:
        return int(m.group(1))
    stem = os.path.splitext(filename)[0]
    if stem.isdigit():
        return int(stem)
    return None


def sorted_frame_paths(image_dir: str, exts: Tuple[str, ...]) -> List[str]:
    paths = [
        os.path.join(image_dir, f)
        for f in os.listdir(image_dir)
        if f.lower().endswith(exts)
    ]

    def sort_key(p: str) -> Tuple[int, str]:
        idx = parse_frame_index(os.path.basename(p))
        return (idx if idx is not None else 10**9, p)

    return sorted(paths, key=sort_key)


def is_two_digit_id(name: str) -> bool:
    return bool(re.match(r"^\d{2}$", name))


def _frame_indices_from_json_payload(data: object) -> List[int]:
    """Collect timeline indices from holistic-style JSON (list or ``{frames: [...]}``)."""
    out: List[int] = []
    if isinstance(data, list):
        seq = data
    elif isinstance(data, dict) and isinstance(data.get("frames"), list):
        seq = data["frames"]
    else:
        return out
    for i, fr in enumerate(seq):
        if not isinstance(fr, dict):
            continue
        if "frame_index" in fr:
            try:
                out.append(int(fr["frame_index"]))
            except (TypeError, ValueError):
                continue
        else:
            out.append(i)
    return out


def _resolve_face_crop_path(crop_dir: str, fi: int, exts: Tuple[str, ...]) -> Optional[str]:
    """Return path to ``face_{fi:06d}.{ext}`` under ``crop_dir`` if it exists, else ``None``."""
    if not os.path.isdir(crop_dir):
        return None
    for ext in exts:
        p = os.path.join(crop_dir, f"face_{fi:06d}{ext}")
        if os.path.isfile(p):
            return p
    return None


def discover_holistic_json_timeline(session_dir: str) -> List[int]:
    """
    Sorted unique source-frame indices from holistic ``*.json`` in the session folder (union).

    This matches ``tic_video_processor``: every processed frame is written to landmarks JSON,
    while ``cropped_faces`` may omit frames when no face is detected. Training windows should use
    this dense timeline when JSON is present (see :func:`collect_holistic_windows`).
    """
    indices: Set[int] = set()
    try:
        names = sorted(os.listdir(session_dir))
    except OSError:
        return []
    for name in names:
        if not name.endswith(".json"):
            continue
        path = os.path.join(session_dir, name)
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        for fi in _frame_indices_from_json_payload(data):
            indices.add(fi)
    return sorted(indices)


def append_windows_for_paths(
    full_paths: List[str],
    image_dir: str,
    video_folder: str,
    legacy_label: Optional[int],
    video_key: str,
    window_len: int,
    window_stride: int,
    frame_sample_interval: int,
    group_id_for_key,
    out: List[SampleDict],
    slot_face_crop_valid: Optional[List[float]] = None,
) -> None:
    n = len(full_paths)
    if n == 0:
        return
    if slot_face_crop_valid is not None and len(slot_face_crop_valid) != n:
        raise ValueError(
            f"slot_face_crop_valid length {len(slot_face_crop_valid)} != full_paths {n}"
        )
    subsampled_positions = list(range(0, n, frame_sample_interval))
    w, st = window_len, window_stride
    if len(subsampled_positions) < w:
        return
    gid = group_id_for_key(video_key)
    for s in range(0, len(subsampled_positions) - w + 1, st):
        chunk_pos = subsampled_positions[s : s + w]
        chunk_paths = [full_paths[i] for i in chunk_pos]
        chunk_fi: List[int] = []
        for p, pos in zip(chunk_paths, chunk_pos):
            fi = parse_frame_index(os.path.basename(p))
            chunk_fi.append(fi if fi is not None else pos)
        sample: SampleDict = {
            "frame_paths": chunk_paths,
            "frame_indices": chunk_fi,
            "full_path_indices": chunk_pos,
            "full_list_len": n,
            "video_folder": video_folder,
            "legacy_label": legacy_label,
            "image_dir": image_dir,
            "group_id": gid,
        }
        if slot_face_crop_valid is not None:
            sample["face_crop_valid"] = [slot_face_crop_valid[i] for i in chunk_pos]
        out.append(sample)


def collect_holistic_windows(
    root: str,
    window_len: int,
    window_stride: int,
    frame_sample_interval: int,
    exts: Tuple[str, ...],
    video_key_to_group: Dict[str, int],
) -> List[SampleDict]:
    """
    Holistic layout: ``root/<participant>/<video>/`` with optional ``cropped_faces/``.

    **Timeline:** when any session ``*.json`` yields frame indices (e.g. ``*_landmarks.json`` from
    ``tic_video_processor``), that **dense JSON timeline** defines sliding windows — not the sparse
    list of saved crops (crops omit frames with no detectable face). Per-slot ``face_crop_valid``
    is set from on-disk crop presence; ViT uses black placeholders where a crop is missing.

    If there is **no** usable JSON timeline, falls back to ``cropped_faces`` image list only
    (legacy / incomplete exports).
    """
    out: List[SampleDict] = []
    if not os.path.isdir(root):
        return out

    def gid_for(k: str) -> int:
        if k not in video_key_to_group:
            video_key_to_group[k] = len(video_key_to_group)
        return video_key_to_group[k]

    n_sessions_json_timeline = 0
    n_sessions_json_missing_some_crops = 0
    n_crop_only = 0
    for participant in sorted(os.listdir(root)):
        pdir = os.path.join(root, participant)
        if not os.path.isdir(pdir):
            continue
        for vf in sorted(os.listdir(pdir)):
            vpath = os.path.join(pdir, vf)
            if not os.path.isdir(vpath):
                continue
            cf = os.path.join(vpath, "cropped_faces")
            json_fis = discover_holistic_json_timeline(vpath)
            crop_paths = sorted_frame_paths(cf, exts) if os.path.isdir(cf) else []

            vk = f"{participant}/{vf}"

            if json_fis:
                n_sessions_json_timeline += 1
                marker_root = os.path.join(vpath, "_holistic_json_timeline")
                full_paths: List[str] = []
                slot_valid: List[float] = []
                for fi in json_fis:
                    rp = _resolve_face_crop_path(cf, fi, exts)
                    if rp is not None:
                        full_paths.append(rp)
                        slot_valid.append(1.0)
                    else:
                        full_paths.append(
                            os.path.join(marker_root, f"face_{fi:06d}.jpg")
                        )
                        slot_valid.append(0.0)
                image_dir_for_sample = cf if os.path.isdir(cf) else vpath
                if sum(slot_valid) < len(slot_valid):
                    n_sessions_json_missing_some_crops += 1
                append_windows_for_paths(
                    full_paths,
                    image_dir_for_sample,
                    vf,
                    None,
                    vk,
                    window_len,
                    window_stride,
                    frame_sample_interval,
                    gid_for,
                    out,
                    slot_face_crop_valid=slot_valid,
                )
                continue

            if crop_paths:
                n_crop_only += 1
                append_windows_for_paths(
                    crop_paths,
                    cf,
                    vf,
                    None,
                    vk,
                    window_len,
                    window_stride,
                    frame_sample_interval,
                    gid_for,
                    out,
                    slot_face_crop_valid=None,
                )
                continue

    if n_sessions_json_timeline:
        _log_sw.info(
            "Holistic windowing: %s video folder(s) used landmarks JSON as the dense timeline "
            "(sliding windows follow source frame_index, not sparse cropped_faces).",
            n_sessions_json_timeline,
        )
    if n_sessions_json_missing_some_crops:
        _log_sw.info(
            "%s of those had at least one frame without a saved face crop "
            "(ViT: black frame + face_crop_valid=0).",
            n_sessions_json_missing_some_crops,
        )
    if n_crop_only:
        _log_sw.warning(
            "Holistic windowing: %s video folder(s) used **crop-only** timeline (no parsable "
            "*.json frame_index). Windows follow sparse crops only — prefer exporting landmarks "
            "JSON for dense alignment with labels and blend/landmark streams.",
            n_crop_only,
        )
    return out


def _session_has_at_least_one_window(
    n_frames: int, window_len: int, frame_sample_interval: int
) -> bool:
    subsampled = len(range(0, n_frames, max(1, int(frame_sample_interval))))
    return subsampled >= int(window_len)


def list_holistic_cv_video_group_rows(
    root: str,
    window_len: int,
    window_stride: int,
    frame_sample_interval: int,
    exts: Tuple[str, ...],
) -> List[Tuple[str, int]]:
    """
    One ``(video_folder, group_id)`` per session that yields **≥1** sliding window under the same
    rules as :func:`collect_holistic_windows` (no window materialization).

    ``group_id`` assignment order matches ``collect_holistic_windows`` / ``TicThreeStreamSegmentDataset``
    (first session that contributes windows gets 0, then 1, … by ``participant`` / ``vf`` sort order).
    """
    w = int(window_len)
    fi = int(frame_sample_interval)
    _ = int(window_stride)  # stride does not change whether ≥1 window exists
    if w < 1 or fi < 1:
        raise ValueError("window_len, frame_sample_interval must be >= 1")

    video_key_to_group: Dict[str, int] = {}
    rows: List[Tuple[str, int]] = []

    def gid_for(k: str) -> int:
        if k not in video_key_to_group:
            video_key_to_group[k] = len(video_key_to_group)
        return video_key_to_group[k]

    if not os.path.isdir(root):
        return rows

    for participant in sorted(os.listdir(root)):
        pdir = os.path.join(root, participant)
        if not os.path.isdir(pdir):
            continue
        for vf in sorted(os.listdir(pdir)):
            vpath = os.path.join(pdir, vf)
            if not os.path.isdir(vpath):
                continue
            cf = os.path.join(vpath, "cropped_faces")
            json_fis = discover_holistic_json_timeline(vpath)
            crop_paths = sorted_frame_paths(cf, exts) if os.path.isdir(cf) else []
            vk = f"{participant}/{vf}"

            if json_fis:
                n = len(json_fis)
                if not _session_has_at_least_one_window(n, w, fi):
                    continue
                gid = gid_for(vk)
                rows.append((vf, gid))
                continue

            if crop_paths:
                n = len(crop_paths)
                if not _session_has_at_least_one_window(n, w, fi):
                    continue
                gid = gid_for(vk)
                rows.append((vf, gid))
                continue

    return rows


def list_legacy_cv_video_group_rows(
    root: str,
    window_len: int,
    window_stride: int,
    frame_sample_interval: int,
    exts: Tuple[str, ...],
    class_to_idx: Dict[str, int],
) -> List[Tuple[str, int]]:
    """
    One ``(label, group_id)`` per legacy segment that yields **≥1** window (same rules as
    :func:`collect_legacy_windows`). ``label`` is ``"{cls_name}/{vid}/{seg}"`` for baseline manifests.
    """
    w = int(window_len)
    fi = int(frame_sample_interval)
    _ = int(window_stride)
    video_key_to_group: Dict[str, int] = {}
    rows: List[Tuple[str, int]] = []

    def gid_for(k: str) -> int:
        if k not in video_key_to_group:
            video_key_to_group[k] = len(video_key_to_group)
        return video_key_to_group[k]

    for cls_name, _cls_idx in class_to_idx.items():
        cls_dir = os.path.join(root, cls_name)
        if not os.path.isdir(cls_dir):
            continue
        for vid in sorted(os.listdir(cls_dir)):
            vid_dir = os.path.join(cls_dir, vid)
            if not os.path.isdir(vid_dir) or not is_two_digit_id(vid):
                continue
            for seg in sorted(os.listdir(vid_dir)):
                if not seg.startswith("segment_"):
                    continue
                seg_dir = os.path.join(vid_dir, seg)
                if not os.path.isdir(seg_dir):
                    continue
                full_paths = sorted_frame_paths(seg_dir, exts)
                if not full_paths:
                    continue
                n = len(full_paths)
                if not _session_has_at_least_one_window(n, w, fi):
                    continue
                vk = f"legacy:{cls_name}/{vid}/{seg}"
                gid = gid_for(vk)
                label = f"{cls_name}/{vid}/{seg}"
                rows.append((label, gid))
    return rows


def collect_legacy_windows(
    root: str,
    window_len: int,
    window_stride: int,
    frame_sample_interval: int,
    exts: Tuple[str, ...],
    class_to_idx: Dict[str, int],
    video_key_to_group: Dict[str, int],
) -> List[SampleDict]:
    out: List[SampleDict] = []

    def gid_for(k: str) -> int:
        if k not in video_key_to_group:
            video_key_to_group[k] = len(video_key_to_group)
        return video_key_to_group[k]

    for cls_name, cls_idx in class_to_idx.items():
        cls_dir = os.path.join(root, cls_name)
        if not os.path.isdir(cls_dir):
            continue
        for vid in sorted(os.listdir(cls_dir)):
            vid_dir = os.path.join(cls_dir, vid)
            if not os.path.isdir(vid_dir) or not is_two_digit_id(vid):
                continue
            for seg in sorted(os.listdir(vid_dir)):
                if not seg.startswith("segment_"):
                    continue
                seg_dir = os.path.join(vid_dir, seg)
                if not os.path.isdir(seg_dir):
                    continue
                full_paths = sorted_frame_paths(seg_dir, exts)
                if not full_paths:
                    continue
                vk = f"legacy:{cls_name}/{vid}/{seg}"
                append_windows_for_paths(
                    full_paths,
                    seg_dir,
                    "",
                    cls_idx,
                    vk,
                    window_len,
                    window_stride,
                    frame_sample_interval,
                    gid_for,
                    out,
                )
    return out
