"""
Multi-stream tic training dataset: sliding windows with RGB crops, blendshapes, face mesh,
body pose, and frame-level labels (holistic or legacy).

Module: ``holistic.data.dataset`` — import ``TicThreeStreamSegmentDataset`` from here or from
``holistic.data``.

Temporal sampling (holistic + legacy):
  * ``frame_sample_interval``: keep every k-th frame from the on-disk sorted list (1 = all files).
  * ``window_len`` (T): consecutive frames per training sample (sliding window length).
  * ``window_stride``: step between window starts on the subsampled index axis.
  * ``source_video_fps``: maps ``frame_index`` to seconds for Excel tic intervals (default **30**;
    training script fixes this; subsampling is ``frame_sample_interval`` only).

Each dataset index = one sliding window (frame-level labels for T steps), not a whole video
resampled to T keyframes.

Label modes:
  1) Excel annotation (holistic): per-frame binary labels from tic time intervals.
  2) Legacy: folder ``tic`` / ``non-tic`` segment-level class broadcast to each frame in the window.

Holistic layout:
  ``root/<participant>/<video_session_folder>/cropped_faces/face_<frame_index>.jpg`` (optional).
  When ``*.json`` exports exist (e.g. ``*_landmarks.json``), sliding windows follow the **dense
  JSON ``frame_index`` timeline**; ``cropped_faces`` may omit frames (no face detected). Missing
  crops use black RGB + ``face_crop_valid=0`` for the ViT stream. If no JSON yields indices,
  windows fall back to the sparse sorted crop file list only.

Face landmarks: ``[C, T, N]`` with ``C`` 3 or 7 (default **7**: xyz + visibility + accel);
batch ``[B, C, T, N]``.
Body pose (optional): ``[C, T, 33]`` with ``C`` 3 or 7 from holistic JSON; batch ``[B, C, T, 33]``.
Body pose loading is implemented in :mod:`holistic.data.body_dataset` (same package level as this module).

Each ``__getitem__`` / ``_load_sample`` row returns eight tensors for ``collate_three_stream``:
``frames, blends, landmarks, labels, group_id (scalar), face_valid, body_pose, frame_ix ([T])``.
``group_id`` matches ``sample_group_id`` (CV grouping); ``frame_ix`` lists source frame indices for that window.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm

try:
    import pandas as pd
except ImportError as e:
    pd = None
    _PANDAS_ERR = e
else:
    _PANDAS_ERR = None

from holistic.data.utils.blend_io import build_blend_for_window
from holistic.data.utils.face_mesh_io import build_face_landmark_tensor_for_window
from holistic.data.utils.sliding_windows import (
    collect_holistic_windows,
    collect_legacy_windows,
)
from holistic.data.utils import tic_annotation

SampleDict = Dict[str, Any]
log_ds = logging.getLogger(__name__)


def _content_roots(image_dir: str) -> List[str]:
    roots = [image_dir]
    if os.path.basename(image_dir).lower() == "cropped_faces":
        parent = os.path.dirname(image_dir)
        if parent:
            roots.insert(0, parent)
    return roots


class TicThreeStreamSegmentDataset(Dataset):
    """
    Args:
        root: Holistic output root or legacy ``cropped_faces`` root.
        window_len: Number of frames per sample (temporal length T for the model).
        window_stride: Start index step between consecutive windows on the subsampled timeline.
        frame_sample_interval: Use every k-th frame from the sorted file list (1 = no skipping).
        source_video_fps: FPS for ``time_sec = frame_index / fps`` (default 30 Hz source timeline).
        annotation_path: Optional Excel with tic intervals.
        target_len: Deprecated alias for ``window_len`` if ``window_len`` is omitted (backward compat).
        use_body_pose: If True, load pose from ``*_landmarks.json`` next to ``cropped_faces`` (holistic layout).
        face_motion_channels: ``3`` = xyz only; ``7`` = x,y,z, visibility, ax,ay,az (aligned with body stream).
        body_motion_channels: ``3`` = xyz only; ``7`` = x,y,z, visibility, ax,ay,az (matches body trainer).
        strict_body_pose: If True, raise when JSON is missing while ``use_body_pose`` is True.
        load_rgb_frames: If True, read cropped-face images from disk (needed for the ViT crop stream).
            If False and the trainer does not use that stream, skips PIL I/O and returns a zero
            placeholder tensor of shape ``[T, 3, 224, 224]`` for collate compatibility.
        preload_windows_to_ram: If True, after indexing runs once over all windows and keeps tensors
            in RAM so epochs do not touch HDD for blend / landmarks / body (typ. hundreds of MB for
            ~2k windows). Requires ``load_rgb_frames=False`` (RGB would need huge RAM and would fix
            train-time augmentations if cached).
        excel_positive_tic_types: If set (e.g. ``("Motor Tic", "Complex Tic")``), only those Excel
            ``Tic type`` rows define positive tic time (e.g. exclude ``Vocal Tic`` when audio is unused).
            ``None`` uses every annotated interval (legacy).
    """

    def __init__(
        self,
        root,
        window_len: Optional[int] = None,
        window_stride: int = 8,
        frame_sample_interval: int = 1,
        target_len: Optional[int] = None,
        mode: str = "train",
        blend_dim: int = 52,
        exts=(".jpg", ".jpeg", ".png"),
        use_blend: bool = True,
        blend_folder_candidates=("blendshapes", "landmarks"),
        blend_exts=(".npy", ".txt", ".csv"),
        strict_blend: bool = False,
        face_lm_count: int = 468,
        annotation_path: Optional[str] = None,
        source_video_fps: float = 30.0,
        use_approved_only: bool = False,
        use_body_pose: bool = False,
        face_motion_channels: int = 7,
        body_motion_channels: int = 7,
        strict_body_pose: bool = False,
        load_rgb_frames: bool = True,
        preload_windows_to_ram: bool = False,
        excel_positive_tic_types: Optional[Tuple[str, ...]] = None,
    ):
        if annotation_path and pd is None:
            raise ImportError(
                "pandas (and openpyxl for .xlsx) are required when annotation_path is set"
            ) from _PANDAS_ERR

        if window_len is None:
            window_len = target_len if target_len is not None else 16
        if window_len < 1:
            raise ValueError("window_len must be >= 1")
        if window_stride < 1:
            raise ValueError("window_stride must be >= 1")
        if frame_sample_interval < 1:
            raise ValueError("frame_sample_interval must be >= 1")

        self.root = root
        self.window_len = int(window_len)
        self.window_stride = int(window_stride)
        self.frame_sample_interval = int(frame_sample_interval)
        self.mode = mode
        self.blend_dim = blend_dim
        self.exts = tuple(e.lower() for e in exts)
        self.use_blend = use_blend
        self.blend_folder_candidates = tuple(blend_folder_candidates)
        self.blend_exts = tuple(blend_exts)
        self.strict_blend = strict_blend
        self.face_lm_count = face_lm_count
        self.annotation_path = annotation_path
        self.source_video_fps = float(source_video_fps)
        self.use_approved_only = use_approved_only
        self.use_body_pose = bool(use_body_pose)
        self.face_motion_channels = int(face_motion_channels)
        if self.face_motion_channels not in (3, 7):
            raise ValueError("face_motion_channels must be 3 or 7")
        self.body_motion_channels = int(body_motion_channels)
        if self.body_motion_channels not in (3, 7):
            raise ValueError("body_motion_channels must be 3 or 7")
        self.strict_body_pose = bool(strict_body_pose)
        self.load_rgb_frames = bool(load_rgb_frames)
        self.preload_windows_to_ram = bool(preload_windows_to_ram)
        self.excel_positive_tic_types: Optional[Tuple[str, ...]] = None
        if excel_positive_tic_types is not None:
            self.excel_positive_tic_types = tuple(
                str(x).strip() for x in excel_positive_tic_types if str(x).strip()
            ) or None
        self._pose_json_cache: Dict[str, Tuple[List[int], np.ndarray]] = {}
        self._ram_cache: Optional[
            List[
                Tuple[
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                ]
            ]
        ] = None

        self._tic_intervals: Dict[str, List[Tuple[float, float]]] = {}
        if annotation_path:
            self._tic_intervals = tic_annotation.load_tic_intervals_from_excel(
                annotation_path,
                self.use_approved_only,
                pd,
                positive_tic_types=self.excel_positive_tic_types,
            )

        if self.mode == "train":
            self.frame_transform = transforms.Compose(
                [
                    transforms.Resize((224, 224)),
                    transforms.ColorJitter(
                        brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
                    ),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.ToTensor(),
                ]
            )
        else:
            self.frame_transform = transforms.Compose(
                [
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                ]
            )

        self.class_to_idx = {"non-tic": 0, "tic": 1}
        self._video_key_to_group: Dict[str, int] = {}
        self.samples: List[SampleDict] = self._collect_samples()
        print(
            f" Collected {len(self.samples)} sliding windows (W={self.window_len}, "
            f"stride={self.window_stride}, frame_interval={self.frame_sample_interval}) from {self.root}"
        )

        if self.preload_windows_to_ram:
            if self.load_rgb_frames:
                raise ValueError(
                    "preload_windows_to_ram=True is incompatible with load_rgb_frames=True "
                    "(memory would be very large and train-time image augmentation would be fixed)."
                )
            n = len(self.samples)
            log_ds.info(
                "Preloading %s windows to RAM (blend/landmark/body tensors; shared zero frame buffer)",
                n,
            )
            zf = torch.zeros(self.window_len, 3, 224, 224, dtype=torch.float32)
            self._ram_cache = []
            for i in tqdm(range(n), desc="Preload windows to RAM", leave=False):
                self._ram_cache.append(self._load_sample(i, frame_tensor=zf))
            log_ds.info("Preload finished (%s windows).", n)

    def sample_group_id(self, idx: int) -> int:
        """Stable group id for GroupKFold (one id per source video / legacy segment)."""
        return int(self.samples[idx]["group_id"])

    def _collect_samples(self) -> List[SampleDict]:
        self._video_key_to_group = {}
        w, st, fi = self.window_len, self.window_stride, self.frame_sample_interval
        if self.annotation_path:
            return collect_holistic_windows(
                self.root,
                w,
                st,
                fi,
                self.exts,
                self._video_key_to_group,
            )
        return collect_legacy_windows(
            self.root,
            w,
            st,
            fi,
            self.exts,
            self.class_to_idx,
            self._video_key_to_group,
        )

    def _seconds_inside_tic(self, video_folder_name: str, t_sec: float) -> bool:
        return tic_annotation.seconds_inside_tic(
            self._tic_intervals, video_folder_name, t_sec
        )

    def _build_body_pose_for_window(
        self,
        search_roots: List[str],
        frame_indices: List[int],
        T: int,
    ) -> np.ndarray:
        """Pose sequence ``[C, T, 33]`` from holistic ``*_landmarks.json`` (or zeros)."""
        from holistic.data.body_dataset import (
            POSE_NUM_JOINTS,
            body_tensor_xyz_or_7ch,
            find_holistic_landmarks_json,
            gather_pose_for_frame_indices,
            load_pose_timeseries_from_holistic_json,
        )

        c_out = self.body_motion_channels
        if not self.use_body_pose:
            return np.zeros((c_out, T, POSE_NUM_JOINTS), dtype=np.float32)

        parent = search_roots[0] if search_roots else ""
        json_p = find_holistic_landmarks_json(parent)
        if json_p is None:
            if self.strict_body_pose:
                raise FileNotFoundError(
                    f"No *_landmarks.json under {parent!r} (holistic video session folder)"
                )
            return np.zeros((c_out, T, POSE_NUM_JOINTS), dtype=np.float32)

        if json_p not in self._pose_json_cache:
            try:
                self._pose_json_cache[json_p] = load_pose_timeseries_from_holistic_json(
                    json_p
                )
            except json.JSONDecodeError as e:
                if self.strict_body_pose:
                    raise RuntimeError(
                        f"Pose JSON is invalid or truncated: {json_p!r} "
                        f"(line {e.lineno}, col {e.colno}: {e.msg}). Re-export landmarks or fix the file."
                    ) from e
                log_ds.warning(
                    "Invalid/truncated pose JSON %s (line %s col %s: %s); using zero body pose.",
                    json_p,
                    e.lineno,
                    e.colno,
                    e.msg,
                )
                self._pose_json_cache[json_p] = (
                    [],
                    np.zeros((0, POSE_NUM_JOINTS, 4), dtype=np.float32),
                )
            except UnicodeDecodeError as e:
                if self.strict_body_pose:
                    raise RuntimeError(
                        f"Pose JSON is not valid UTF-8: {json_p!r}: {e}"
                    ) from e
                log_ds.warning(
                    "Pose JSON is not valid UTF-8 %s: %s; using zero body pose.",
                    json_p,
                    e,
                )
                self._pose_json_cache[json_p] = (
                    [],
                    np.zeros((0, POSE_NUM_JOINTS, 4), dtype=np.float32),
                )

        fis, mat = self._pose_json_cache[json_p]
        if not fis or mat.shape[0] == 0:
            return np.zeros((c_out, T, POSE_NUM_JOINTS), dtype=np.float32)
        pose_t = gather_pose_for_frame_indices(fis, mat, frame_indices)
        return body_tensor_xyz_or_7ch(pose_t, self.body_motion_channels)

    def __len__(self):
        return len(self.samples)

    def frame_labels_for_index(self, idx: int) -> torch.Tensor:
        """
        Per-frame class IDs for window ``idx`` (Excel tic intervals or legacy folder label only).

        Does not read blend, face mesh, body JSON, or images.
        """
        s = self.samples[idx]
        frame_indices: List[int] = s["frame_indices"]
        video_folder: str = s["video_folder"]
        legacy_label: Optional[int] = s["legacy_label"]
        T = len(frame_indices)
        if T != self.window_len:
            raise RuntimeError(
                f"Window length mismatch: expected {self.window_len}, got {T}"
            )
        fps = max(self.source_video_fps, 1e-6)
        label_list: List[int] = []
        for fi in frame_indices:
            t_sec = float(fi) / fps
            if legacy_label is not None:
                label_list.append(int(legacy_label))
            else:
                label_list.append(
                    1 if self._seconds_inside_tic(video_folder, t_sec) else 0
                )
        return torch.tensor(label_list, dtype=torch.long)

    def __getitem__(self, idx: int):
        if self._ram_cache is not None:
            return self._ram_cache[idx]
        return self._load_sample(idx)

    def _load_sample(
        self,
        idx: int,
        frame_tensor: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        s = self.samples[idx]
        frame_paths: List[str] = s["frame_paths"]
        frame_indices: List[int] = s["frame_indices"]
        full_path_indices: List[int] = s["full_path_indices"]
        full_list_len: int = s["full_list_len"]
        video_folder: str = s["video_folder"]
        image_dir: str = s["image_dir"]
        search_roots = _content_roots(image_dir)

        T = len(frame_paths)
        wlen = self.window_len
        if T != wlen:
            raise RuntimeError(f"Window length mismatch: expected {wlen}, got {T}")

        group_id_tensor = torch.tensor(int(s["group_id"]), dtype=torch.long)

        if self.load_rgb_frames:
            if frame_tensor is not None:
                raise ValueError("frame_tensor override is only used when load_rgb_frames=False")
            if "face_crop_valid" in s:
                face_valid_list = [float(x) for x in s["face_crop_valid"]]
            else:
                face_valid_list = [1.0] * len(frame_paths)
            black = Image.new("RGB", (224, 224), (0, 0, 0))
            frames = []
            face_valid_out: List[float] = []
            for p, v in zip(frame_paths, face_valid_list):
                ok = v > 0.5 and os.path.isfile(p)
                if ok:
                    with Image.open(p) as img:
                        frames.append(self.frame_transform(img.convert("RGB")))
                    face_valid_out.append(1.0)
                else:
                    frames.append(self.frame_transform(black))
                    face_valid_out.append(0.0)
            frame_tensor = torch.stack(frames, dim=0)
            face_valid = torch.tensor(face_valid_out, dtype=torch.float32)
        else:
            if frame_tensor is None:
                frame_tensor = torch.zeros(T, 3, 224, 224, dtype=torch.float32)
            if "face_crop_valid" in s:
                face_valid = torch.tensor(s["face_crop_valid"], dtype=torch.float32)
            else:
                face_valid = torch.ones(T, dtype=torch.float32)

        label_t = self.frame_labels_for_index(idx)

        blend = build_blend_for_window(
            search_roots,
            frame_paths,
            frame_indices,
            full_path_indices,
            full_list_len,
            T,
            full_list_len,
            self.blend_dim,
            self.blend_exts,
            self.blend_folder_candidates,
        )
        if self.strict_blend and not np.any(blend != 0):
            raise FileNotFoundError(
                f"No blend features found for window under {image_dir}"
            )

        blend_tensor = torch.from_numpy(np.asarray(blend, dtype=np.float32))
        landmark_np = build_face_landmark_tensor_for_window(
            search_roots,
            frame_indices,
            full_path_indices,
            full_list_len,
            T,
            self.face_lm_count,
            self.face_motion_channels,
        )
        landmark_tensor = torch.from_numpy(landmark_np)

        frame_ix_tensor = torch.tensor(frame_indices, dtype=torch.long)
        if face_valid.numel() != T:
            raise RuntimeError(
                f"face_crop_valid length {face_valid.numel()} != window T={T}"
            )

        body_np = self._build_body_pose_for_window(search_roots, frame_indices, T)
        body_tensor = torch.from_numpy(body_np)

        return (
            frame_tensor,
            blend_tensor.transpose(0, 1),
            landmark_tensor,
            label_t,
            group_id_tensor,
            face_valid,
            body_tensor,
            frame_ix_tensor,
        )
