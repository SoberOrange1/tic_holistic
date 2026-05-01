#!/usr/bin/env python3
"""
Train / evaluate fusion over one, two, or three streams (cropped faces + blendshapes + landmarks).

Run from the **repository root** ``tic_holistic`` (so ``DATA/`` paths in config resolve)::

    cd /path/to/tic_holistic
    pip install -r requirements.txt
    python -m holistic.training.train_three_stream

**Temporal sampling:** each dataset index is a **sliding window** of ``window_len`` consecutive
frames (after optional ``frame_sample_interval`` subsampling on the sorted crop list), stepped by
``window_stride``. This is frame-level windowing, not “one video → T keyframes”.

**Timeline:** source video is assumed **30 Hz** for ``time_sec = frame_index / 30`` when aligning Excel
tic intervals; use ``frame_sample_interval`` if crops were extracted sparser than every source frame.

**Landmarks** are ``[C, T, N]`` per sample with ``C`` 3 or 7 (default 7); the landmark stream
uses **MotionPatches + ViT** (see ``holistic.models.face_motion_patches_encoder``).

**Streams (enforced):** ``body`` is **always** included. At least **one** face modality among
``vit``, ``blend``, ``landmark`` is required. Example defaults::

    ("vit", "blend", "landmark", "body")

Override order on the CLI (must still satisfy the rules)::

    python -m holistic.training.train_three_stream --streams vit,landmark,body

Data and hyperparameters (optional; paths relative to repo root when using ``-m``)::

    python -m holistic.training.train_three_stream --data-root DATA/output --experiment-name my_run
    python -m holistic.training.train_three_stream --experiment-name exp1 --output-dir /path/to/custom_out
    # Writes /path/to/custom_out/exp1/train.log, training_config.json, checkpoints/*.pth
    python -m holistic.training.train_three_stream --epochs 30 --batch-size 8 --lr 3e-4

Training uses **AdamW** with **weight decay**, grouped **motion_lr** (LoRA) / **head_lr** (rest),
optional **warmup**, and per-epoch **cosine** or **step** LR schedule (see config keys).
Per-fold **balanced** ``CrossEntropyLoss`` class weights are computed from train-split per-frame
labels unless ``ce_class_weight`` is ``none`` or ``--no-balanced-ce-class-weights`` is passed.
A concise English summary and all ``log.info`` lines are appended to
``{results_dir}/{experiment_name}/train.log``; the full resolved dict is saved as
``training_config.json`` in that same run folder. Checkpoints (``.pth``) go under
``{results_dir}/{experiment_name}/checkpoints/``.

Order matters: embeddings concatenate in this order. In ``per_frame`` training, streams are
fused into **per-timestep** features over the window (see ``holistic.models.fusion``). Use
``--val-aggregate-overlapping-frames`` so val acc/F1 count each physical frame once when windows
overlap.

**Train/val:** K-fold cross-validation only—no test split here. With ``GroupKFold`` (≥2 videos),
each fold uses about ``(K-1)/K`` of **source groups** (whole videos) for training and ``1/K``
for validation **by group count**; the fraction of **windows** in train vs val can differ
because videos have different lengths. With only one group, the code falls back to shuffled
``KFold`` on windows (not ideal). For final **test** evaluation, use a separate output folder
of processed videos and a dedicated eval script pointing ``segment_root`` there.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupKFold, KFold
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from holistic.data.dataset import TicThreeStreamSegmentDataset
from holistic.models.body_motion_patches_encoder import BodyMotionPatchesEncoder
from holistic.models.face_motion_patches_encoder import FaceMotionPatchesEncoder
from holistic.models.fusion import ThreeStreamFusionModel
from holistic.models.encoders import ViTFrameEncoder

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("three_stream")

_STREAM_NAMES = frozenset({"vit", "blend", "landmark", "body"})
_FACE_STREAMS = frozenset({"vit", "blend", "landmark"})


def validate_active_streams(streams: Tuple[str, ...]) -> Tuple[str, ...]:
    """
    Training policy: ``body`` is always used; at least one face modality is required.

    Face modalities: ``vit`` (crops), ``blend`` (blendshapes), ``landmark`` (face mesh motion).
    """
    if not streams:
        raise ValueError("active_streams must be non-empty")
    if len(set(streams)) != len(streams):
        raise ValueError(f"active_streams must not repeat names; got {streams}")
    for s in streams:
        if s not in _STREAM_NAMES:
            raise ValueError(
                f"Unknown stream {s!r}; use one of {sorted(_STREAM_NAMES)}"
            )
    if "body" not in streams:
        raise ValueError("active_streams must include 'body' (body stream is required).")
    if not _FACE_STREAMS.intersection(streams):
        raise ValueError(
            "active_streams must include at least one face stream: "
            "one or more of 'vit', 'blend', 'landmark'."
        )
    return tuple(streams)


def resolve_run_paths(cfg: dict) -> None:
    """
    ``results_dir`` is the **parent** directory; ``experiment_name`` is a subfolder per run.

    Sets ``cfg['run_dir']`` (all non-checkpoint artifacts) and ``cfg['checkpoints_dir']``.
    """
    parent = os.path.normpath(str(cfg["results_dir"]))
    cfg["results_dir"] = parent
    raw = cfg.get("experiment_name")
    if raw is None or not str(raw).strip():
        exp = "run"
    else:
        exp = str(raw).strip()
    cfg["experiment_name"] = exp
    run_dir = os.path.normpath(os.path.join(parent, exp))
    cfg["run_dir"] = run_dir
    cfg["checkpoints_dir"] = os.path.join(run_dir, "checkpoints")


def _config_to_jsonable(obj: Any) -> Any:
    """Make config nested structures JSON-serializable (tuples → lists)."""
    if isinstance(obj, dict):
        return {k: _config_to_jsonable(v) for k, v in sorted(obj.items())}
    if isinstance(obj, tuple):
        return [_config_to_jsonable(x) for x in obj]
    if isinstance(obj, list):
        return [_config_to_jsonable(x) for x in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def attach_results_file_logger(run_dir: str) -> str:
    """
    Append ``train.log`` under ``run_dir`` and attach it to the ``three_stream`` logger.
    Idempotent if the same path is already attached.
    """
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "train.log")
    abs_path = os.path.normpath(os.path.abspath(log_path))
    for h in log.handlers:
        if isinstance(h, logging.FileHandler):
            if os.path.normpath(os.path.abspath(h.baseFilename)) == abs_path:
                return log_path
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    log.addHandler(fh)
    return log_path


def save_training_config_json(cfg: dict) -> None:
    """Full resolved config for machine-readable reproducibility."""
    out_path = os.path.join(cfg["run_dir"], "training_config.json")
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(_config_to_jsonable(cfg), f, indent=2, ensure_ascii=False)
        log.info("Full config JSON: %s", out_path)
    except OSError as e:
        log.warning("Could not write %s: %s", out_path, e)


def log_concise_run_settings(cfg: dict, device: torch.device) -> None:
    """
    Short English summary of tunable parameters (console + ``train.log``).
    """
    wlen = _window_len(cfg)
    sch = str(cfg.get("scheduler_type", "cosine")).lower()
    sch_detail = ""
    if sch == "cosine":
        wu = max(0, int(cfg.get("warmup_epochs", 0)))
        tmax = max(1, int(cfg["epochs"]) - wu)
        sch_detail = f"cosine, T_max(steps)={tmax} (after warmup)"
    elif sch == "step":
        sch_detail = (
            f"step, step_size={cfg.get('scheduler_step_size', 30)}, "
            f"gamma={cfg.get('scheduler_gamma', 0.1)}"
        )
    else:
        sch_detail = sch if sch else "none"

    streams_t = tuple(cfg["active_streams"])
    lines = [
        "=== Three-stream training run ===",
        "Data & labels:",
        f"  segment_root: {cfg['segment_root']}",
        f"  annotation_path: {cfg.get('annotation_path')}",
        f"  use_approved_only: {cfg.get('use_approved_only', False)}",
        f"  excel_positive_tic_types: {cfg.get('excel_positive_tic_types')}",
        f"  ce_class_weight: {cfg.get('ce_class_weight', 'balanced')}",
        "Sliding windows:",
        f"  window_len: {wlen}",
        f"  window_stride: {cfg.get('window_stride', 8)}",
        f"  frame_sample_interval: {cfg.get('frame_sample_interval', 1)}",
        f"  source_video_fps: {cfg.get('source_video_fps', 30.0)}",
    ]
    if cfg.get("video_root"):
        lines.append(f"  video_root (JSON↔cv2 check): {cfg['video_root']}")
    lines.extend(
        [
            "Streams (concat order):",
            f"  active_streams: {list(streams_t)}",
            "Optimization:",
            f"  epochs: {cfg['epochs']}",
            f"  batch_size: {cfg['batch_size']}",
            f"  head_lr (TCN / motion ViTs / classifier): {cfg.get('head_lr', cfg.get('lr'))}",
        ]
    )
    if "vit" in streams_t:
        lines.append(
            f"  motion_lr (crop ViT LoRA only): {cfg.get('motion_lr', 1e-5)}"
        )
    lines.extend(
        [
            f"  weight_decay: {cfg.get('weight_decay', 0.01)}",
            f"  warmup_epochs: {cfg.get('warmup_epochs', 0)}",
            f"  scheduler: {sch_detail}",
            "Cross-validation & checkpoints:",
            f"  k_folds: {cfg.get('k_folds', 5)}",
            f"  val_freq: {cfg.get('val_freq', 1)}",
            f"  save_freq: {cfg.get('save_freq', 0)}",
            f"  val_aggregate_overlapping_frames: {cfg.get('val_aggregate_overlapping_frames', False)}",
            "Encoders:",
            "  landmark/body: MotionPatches encoders each wrap timm ViT-Base (two hub loads when both streams are on; not the HF face-crop vit stream).",
        ]
    )
    lines.append(
        "  MotionPatches timm LoRA (face+body when those streams on): "
        f"use={cfg.get('motion_patches_use_lora', False)} "
        f"r={cfg.get('motion_patches_lora_r', 8)} "
        f"alpha={cfg.get('motion_patches_lora_alpha', 32)} "
        f"dropout={cfg.get('motion_patches_lora_dropout', 0.1)} "
        "(targets qkv, proj; backbone frozen; adapters use motion_lr)"
    )
    if "vit" in streams_t:
        lines.append(
            f"  vit (crop): vit_use_lora={cfg.get('vit_use_lora', True)} | "
            f"vit_model_name={cfg.get('vit_model_name', '')}"
        )
    lines.append(
        f"  load_rgb_crops_from_disk: {cfg.get('load_rgb_frames', True)} "
        "(False when vit stream off: no PIL read, frames not moved to GPU)"
    )
    lines.append("  feature dims:")
    if "blend" in streams_t:
        lines.append(f"    blend_dim: {cfg.get('blend_dim', 52)}")
    if "landmark" in streams_t:
        lines.append(
            f"    face_motion_channels: {cfg.get('face_motion_channels', 7)}"
        )
    if "body" in streams_t:
        lines.append(
            f"    body_motion_channels: {cfg.get('body_motion_channels', 7)} | "
            f"strict_body_pose: {cfg.get('strict_body_pose', False)}"
        )
    lines.extend(
        [
            "DataLoader:",
            f"  num_workers: {cfg.get('num_workers', 0)} (CPU prefetch; works with a single GPU)",
            f"  pin_memory: {cfg.get('pin_memory', True) and device.type == 'cuda'}",
            f"  preload_windows_to_ram: {cfg.get('preload_windows_to_ram', False)}",
        ]
    )
    if cfg.get("motion_weak_augment"):
        lines.append(
            f"  motion_weak_augment: train-only xyz noise std={cfg.get('motion_augment_noise_std', 0.005)}"
        )
    lines.extend(
        [
            "Other:",
            f"  results_dir (parent): {cfg['results_dir']}",
            f"  experiment_name: {cfg.get('experiment_name', '')}",
            f"  run_dir: {cfg.get('run_dir', '')}",
            f"  checkpoints_dir: {cfg.get('checkpoints_dir', '')}",
            f"  num_classes: {cfg.get('num_classes', 2)}",
            f"  seed: {cfg.get('seed', 42)}",
            f"  device: {device}",
        ]
    )
    log.info("\n".join(lines))


def default_config():
    """Edit paths and hyperparameters here (paths relative to repo root when using -m)."""
    experiment_name = "three_stream_vit_landmark_body"
    return {
        # Holistic processor layout: <repo>/DATA/output/<participant>/<video>/cropped_faces/
        "segment_root": os.path.join("DATA", "output"),
        "annotation_path": os.path.join("DATA", "annotation", "tic_annotation_english.xlsx"),
        # Fixed 30 Hz source timeline: time_sec = frame_index / 30 for annotation alignment.
        "source_video_fps": 30.0,
        # Optional: raw videos root (same layout as segment_root) for JSON↔cv2 duration check.
        "video_root": None,
        # If True, only Excel rows with Approved==True are tic (most rows are False in draft sheets).
        "use_approved_only": False,
        # Only these Excel ``Tic type`` values define positive tic time (no audio → exclude Vocal).
        # Set to None or use CLI ``--excel-all-tic-types`` to include every row again.
        "excel_positive_tic_types": ("Motor Tic", "Complex Tic"),
        "experiment_name": experiment_name,
        # Parent directory; actual run folder is ``{results_dir}/{experiment_name}/``.
        "results_dir": "results",
        "epochs": 50,
        "batch_size": 4,
        # Optimizer (AdamW + grouped LR, aligned with ``motion_patches_trainer``):
        # ``lr`` / ``head_lr``: TCNs, MotionPatches ViTs, fusion classifier.
        # ``motion_lr``: ViT crop LoRA adapters only (names containing ``lora``).
        "lr": 1e-4,
        "head_lr": 1e-4,
        "motion_lr": 1e-5,
        # AdamW decoupled WD on decay param groups (bias/norm excluded in build_optimizer).
        "weight_decay": 0.01,
        "warmup_epochs": 10,
        # Per-epoch scheduler after warmup: cosine (default), step, or none.
        "scheduler_type": "cosine",
        "scheduler_step_size": 30,
        "scheduler_gamma": 0.1,
        "num_workers": 0,
        # CUDA: pin_memory speeds host->device copies; safe with any GPU count (including 1).
        "pin_memory": True,
        # After one HDD pass, keep blend/landmark/body tensors in RAM (requires load_rgb_frames=False).
        "preload_windows_to_ram": False,
        # Train-loader only: Gaussian noise on xyz (first 3 channels) of landmark & body tensors.
        "motion_weak_augment": False,
        "motion_augment_noise_std": 0.005,
        # Sliding windows on disk frame list (after frame_sample_interval subsampling).
        "window_len": 16,
        "window_stride": 8,
        "frame_sample_interval": 1,
        "blend_dim": 52,
        "face_lm_count": 468,
        "num_classes": 2,
        # Per-frame CrossEntropyLoss: "balanced" = n/(K*count) from each train fold's labels.
        "ce_class_weight": "balanced",
        "seed": 42,
        # body is mandatory; pick ≥1 of vit / blend / landmark for the face side.
        "active_streams": ("vit", "blend", "landmark", "body"),
        "vit_model_name": "trpakov/vit-face-expression",
        "vit_dropout": 0.4,
        "vit_use_lora": True,
        "vit_lora_r": 8,
        "vit_lora_alpha": 32,
        "vit_lora_dropout": 0.1,
        # num_inputs omitted: set in build_model to match ViT hidden_size (e.g. 768).
        "vit_tcn_config": {
            "num_channels": [256, 512],
            "kernel_size": 3,
            "dropout": 0.3,
            "causal": True,
            "use_norm": "weight_norm",
            "activation": "relu",
            "output_projection": 256,
            "input_shape": "NCL",
            "pooling_type": "none",
        },
        "blend_tcn_config": {
            "num_inputs": 52,
            "num_channels": [64, 128, 128],
            "kernel_size": 3,
            "dropout": 0.1,
            "causal": True,
            "use_norm": "batch_norm",
            "activation": "gelu",
            "output_projection": 128,
            "input_shape": "NCL",
            "pooling_type": "none",
        },
        # Face MotionPatches ViT: max_frames must match ``window_len``.
        "face_motion_patch_size": 16,
        "face_motion_vit_name": "vit_base_patch16_224.augreg_in21k",
        "face_kinematic_chains": [
            [33, 159, 133, 145, 362, 386, 263, 374], 
            [70, 107, 105, 300, 336, 334, 10, 9], 
            [1, 2, 98, 327, 196, 419], 
            [61, 291, 0, 17, 11, 14, 39, 269], 
            [152, 175, 396, 5, 4, 454, 234]
        ],  # None -> DEFAULT_FACE_KINEMATIC_CHAINS
        # Face mesh motion: 3 = xyz; 7 = xyz + visibility + accel (default, aligned with body).
        "face_motion_channels": 7,
        # Body pose from holistic ``*_landmarks.json`` (``pose_landmarks``, 33 joints). Dataset always loads when training (``use_body_pose`` True).
        "body_motion_channels": 7,  # 3 = xyz; 7 = xyz + visibility + accel (body trainer layout).
        "body_motion_patch_size": 16,
        "body_motion_vit_name": "vit_base_patch16_224.augreg_in21k",
        # timm MotionPatches ViTs (landmark + body): PEFT LoRA like youtube_body motion_patches_trainer.
        "motion_patches_use_lora": False,
        "motion_patches_lora_r": 8,
        "motion_patches_lora_alpha": 32,
        "motion_patches_lora_dropout": 0.1,
        "body_kinematic_chains": [
            [0, 7, 8, 11, 12], 
            [11, 12, 23, 24], 
            [11, 13, 15, 17, 19, 21, 12, 14, 16, 18, 20, 22], 
            [23, 25, 27, 29, 31], 
            [24, 26, 28, 30, 32]
        ],  # None -> DEFAULT_BODY_KINEMATIC_CHAINS
        "strict_body_pose": False,  # If True, require JSON next to cropped_faces when body stream is on.
        "k_folds": 5,
        # Run validation every N epochs (1 = each epoch). Last epoch always validates.
        "val_freq": 1,
        # Save a periodic checkpoint every N epochs (0 = disabled). Under run_dir/checkpoints/: fold_{k}_epoch_{e}.pth.
        # Best-by-val-F1 weights: run_dir/checkpoints/best_fold_{k}.pth.
        "save_freq": 0,
        # Val: average logits per (GroupKFold group_id, source frame_index) so overlapping windows
        # do not double-count the same physical frame in acc/F1.
        "val_aggregate_overlapping_frames": True,
    }


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate_three_stream(batch):
    frames, blends, landmarks, labels, group_ids, face_valid, body_pose, frame_ix = zip(*batch)
    # labels / frame_ix: [T] per sample -> [B, T]; group_ids: scalar per sample -> [B]
    return (
        torch.stack(frames, dim=0),
        torch.stack(blends, dim=0),
        torch.stack(landmarks, dim=0),
        torch.stack(labels, dim=0),
        torch.stack(group_ids, dim=0),
        torch.stack(face_valid, dim=0),
        torch.stack(body_pose, dim=0),
        torch.stack(frame_ix, dim=0),
    )


def _window_len(cfg) -> int:
    """Temporal length T: prefer ``window_len``, else legacy ``target_len``."""
    return int(cfg.get("window_len") or cfg.get("target_len") or 16)


def _dataset_kwargs(cfg):
    kw = dict(
        root=cfg["segment_root"],
        window_len=_window_len(cfg),
        window_stride=int(cfg.get("window_stride", 8)),
        frame_sample_interval=int(cfg.get("frame_sample_interval", 1)),
        blend_dim=cfg["blend_dim"],
        face_lm_count=cfg["face_lm_count"],
        source_video_fps=float(cfg.get("source_video_fps", 30.0)),
        use_approved_only=cfg.get("use_approved_only", False),
    )
    ap = cfg.get("annotation_path")
    if ap:
        kw["annotation_path"] = ap
    kw["use_body_pose"] = True
    kw["face_motion_channels"] = int(cfg.get("face_motion_channels", 7))
    kw["body_motion_channels"] = int(cfg.get("body_motion_channels", 7))
    kw["strict_body_pose"] = bool(cfg.get("strict_body_pose", False))
    kw["load_rgb_frames"] = bool(cfg.get("load_rgb_frames", True))
    kw["preload_windows_to_ram"] = bool(cfg.get("preload_windows_to_ram", False))
    ptt = cfg.get("excel_positive_tic_types")
    if ptt:
        kw["excel_positive_tic_types"] = tuple(ptt)
    else:
        kw["excel_positive_tic_types"] = None
    return kw


def require_windows_for_cv(n_win: int, segment_root: str, cfg: dict) -> None:
    """
    Fail fast with layout hints when no (or too few) sliding windows exist for K-fold.
    """
    if n_win >= 2:
        return
    w = _window_len(cfg)
    st = int(cfg.get("window_stride", 8))
    fi = int(cfg.get("frame_sample_interval", 1))
    lines = [
        f"Cross-validation needs at least 2 sliding windows; found {n_win}.",
        f"segment_root: {segment_root}",
        f"window_len={w}, window_stride={st}, frame_sample_interval={fi}",
    ]
    if cfg.get("annotation_path"):
        lines.append(
            "With annotation_path (holistic mode), prefer each video folder to include a "
            "landmarks JSON (e.g. *_landmarks.json) with frame_index — sliding windows follow that "
            f"dense timeline (subsampling + window_len {w}). cropped_faces is optional; if present, "
            "missing crop files use black frames + face_crop_valid=0 for ViT."
        )
    else:
        lines.append(
            "Without annotation_path (legacy mode), see holistic/data/README.md for "
            "class/video/segment folder layout."
        )
    if not os.path.isdir(segment_root):
        lines.append("segment_root is missing or not a directory.")
    elif n_win == 0:
        try:
            top = sorted(os.listdir(segment_root))
        except OSError as exc:
            lines.append(f"Could not list segment_root: {exc}")
        else:
            if not top:
                lines.append("segment_root is an empty directory.")
            else:
                preview = top[: min(15, len(top))]
                lines.append(
                    f"segment_root top-level names (first {len(preview)}): {preview!r}"
                )
    if n_win == 1:
        lines.append(
            "Only one window was built; you need more frames per video (lower window_len), "
            "more videos under segment_root, or a smaller frame_sample_interval."
        )
    raise ValueError("\n".join(lines))


def build_cv_split_indices(
    groups: np.ndarray, n_samples: int, k_folds_requested: int, seed: int
):
    """
    Split windows into K folds without leaking the same source video into train and val.

    Uses ``GroupKFold`` on ``groups`` (one group id per holistic video or legacy segment).
    If only a single group exists, falls back to shuffled ``KFold`` on windows.
    """
    if n_samples < 2:
        raise ValueError(
            f"Cross-validation needs at least 2 samples; found {n_samples}. "
            "Training entry points should call require_windows_for_cv() first for layout hints. "
            "Otherwise add more videos, point segment_root at processed output, or adjust "
            "window_len / frame_sample_interval."
        )
    unique_g = np.unique(groups)
    n_g = len(unique_g)
    k_req = int(k_folds_requested)

    if n_g < 2:
        log.warning(
            "Only one group (video/segment); using KFold on windows (possible leakage)."
        )
        k_eff = max(2, min(k_req, n_samples))
        if k_eff != k_req:
            log.warning(
                "KFold: n_splits=%s (requested %s, n_samples=%s).",
                k_eff,
                k_req,
                n_samples,
            )
        splitter = KFold(n_splits=k_eff, shuffle=True, random_state=seed)
        return splitter.split(np.arange(n_samples)), k_eff

    k_eff = max(2, min(k_req, n_g))
    if k_eff != k_req:
        log.warning(
            "GroupKFold: n_splits=%s (requested %s, n_groups=%s).",
            k_eff,
            k_req,
            n_g,
        )
    gkf = GroupKFold(n_splits=k_eff)
    return gkf.split(np.zeros(n_samples), groups=groups), k_eff


def get_fold_loaders(
    cfg,
    train_idx,
    val_idx,
    shared_preloaded_ds: Optional[TicThreeStreamSegmentDataset] = None,
):
    """
    If ``shared_preloaded_ds`` is set (RAM-preloaded, no RGB), reuse one dataset for train/val
    subsets so K folds do not reload from disk.
    """
    from holistic.data.motion_weak_augment import maybe_motion_augment_train_subset

    nw = int(cfg["num_workers"])
    pin_memory = bool(cfg.get("pin_memory", True)) and torch.cuda.is_available()
    persistent_workers = nw > 0

    if shared_preloaded_ds is not None:
        ds = shared_preloaded_ds
        train_loader = DataLoader(
            maybe_motion_augment_train_subset(cfg, Subset(ds, train_idx)),
            batch_size=cfg["batch_size"],
            shuffle=True,
            num_workers=nw,
            collate_fn=collate_three_stream,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
        val_loader = DataLoader(
            Subset(ds, val_idx),
            batch_size=cfg["batch_size"],
            shuffle=False,
            num_workers=nw,
            collate_fn=collate_three_stream,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
        return train_loader, val_loader

    train_ds = TicThreeStreamSegmentDataset(
        mode="train",
        **_dataset_kwargs(cfg),
    )
    val_ds = TicThreeStreamSegmentDataset(
        mode="val",
        **_dataset_kwargs(cfg),
    )
    train_loader = DataLoader(
        maybe_motion_augment_train_subset(cfg, Subset(train_ds, train_idx)),
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=nw,
        collate_fn=collate_three_stream,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        Subset(val_ds, val_idx),
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=nw,
        collate_fn=collate_three_stream,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    return train_loader, val_loader


def build_model(cfg, device):
    active = validate_active_streams(tuple(cfg["active_streams"]))

    vit_encoder = None
    vit_cfg = None
    if "vit" in active:
        vit_encoder = ViTFrameEncoder(
            model_name=cfg["vit_model_name"],
            device=str(device),
            dropout=cfg["vit_dropout"],
            use_lora=cfg["vit_use_lora"],
            lora_r=cfg["vit_lora_r"],
            lora_alpha=cfg["vit_lora_alpha"],
            lora_dropout=cfg["vit_lora_dropout"],
        )
        vit_cfg = dict(cfg["vit_tcn_config"])
        # TCN requires num_inputs == ViT CLS embedding dim (same role as blend_dim for blend TCN).
        vit_cfg["num_inputs"] = int(vit_encoder.hidden_dim)

    blend_cfg = None
    if "blend" in active:
        blend_cfg = dict(cfg["blend_tcn_config"])
        blend_cfg["num_inputs"] = cfg["blend_dim"]

    mp_lora = bool(cfg.get("motion_patches_use_lora", False))
    mp_lora_kw = dict(
        use_lora=mp_lora,
        lora_r=int(cfg.get("motion_patches_lora_r", 8)),
        lora_alpha=int(cfg.get("motion_patches_lora_alpha", 32)),
        lora_dropout=float(cfg.get("motion_patches_lora_dropout", 0.1)),
    )

    landmark_net = None
    if "landmark" in active:
        chains = cfg.get("face_kinematic_chains")
        fch = int(cfg.get("face_motion_channels", 7))
        lm_motion_in_chans = 1 if fch == 3 else 7
        landmark_net = FaceMotionPatchesEncoder(
            num_landmarks=cfg["face_lm_count"],
            kinematic_chains=chains,
            patch_size=cfg.get("face_motion_patch_size", 16),
            max_frames=_window_len(cfg),
            model_name=cfg.get(
                "face_motion_vit_name", "vit_base_patch16_224.augreg_in21k"
            ),
            pretrained=True,
            trainable=True,
            motion_in_chans=lm_motion_in_chans,
            **mp_lora_kw,
        )

    body_net = None
    if "body" in active:
        bch = int(cfg.get("body_motion_channels", 7))
        motion_in_chans = 1 if bch == 3 else 7
        bchains = cfg.get("body_kinematic_chains")
        body_net = BodyMotionPatchesEncoder(
            num_joints=33,
            kinematic_chains=bchains,
            patch_size=cfg.get("body_motion_patch_size", 16),
            max_frames=_window_len(cfg),
            model_name=cfg.get(
                "body_motion_vit_name", "vit_base_patch16_224.augreg_in21k"
            ),
            pretrained=True,
            trainable=True,
            motion_in_chans=motion_in_chans,
            **mp_lora_kw,
        )

    model = ThreeStreamFusionModel(
        num_classes=cfg["num_classes"],
        active_streams=active,
        vit_encoder=vit_encoder,
        vit_tcn_config=vit_cfg,
        blend_tcn_config=blend_cfg,
        landmark_net=landmark_net,
        body_net=body_net,
    )
    return model.to(device)


_NO_DECAY_SUBSTR = ("bias", "norm", "layernorm", "ln", "bn")


def build_optimizer(model: nn.Module, cfg: dict) -> Tuple[AdamW, List[float]]:
    """
    AdamW with decoupled weight decay; LoRA vs non-LoRA learning rates (body trainer style).
    """
    wd = float(cfg.get("weight_decay", 0.01))
    head_lr = float(cfg.get("head_lr", cfg.get("lr", 1e-4)))
    motion_lr = float(cfg.get("motion_lr", 1e-5))

    lora_decay: List[nn.Parameter] = []
    lora_no_decay: List[nn.Parameter] = []
    head_decay: List[nn.Parameter] = []
    head_no_decay: List[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_lora = "lora" in name.lower()
        is_no_decay = any(k in name.lower() for k in _NO_DECAY_SUBSTR)
        if is_lora:
            (lora_no_decay if is_no_decay else lora_decay).append(p)
        else:
            (head_no_decay if is_no_decay else head_decay).append(p)

    param_groups: List[dict] = []
    if lora_decay:
        param_groups.append(
            {"params": lora_decay, "lr": motion_lr, "weight_decay": wd}
        )
    if lora_no_decay:
        param_groups.append(
            {"params": lora_no_decay, "lr": motion_lr, "weight_decay": 0.0}
        )
    if head_decay:
        param_groups.append(
            {"params": head_decay, "lr": head_lr, "weight_decay": wd}
        )
    if head_no_decay:
        param_groups.append(
            {"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0}
        )

    if not param_groups:
        raise ValueError("No trainable parameters in model")

    optimizer = AdamW(param_groups)
    base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
    log.info(
        "AdamW: weight_decay=%s | head_lr=%s motion_lr=%s | groups "
        "lora(decay/nod)=%s/%s head(decay/nod)=%s/%s",
        wd,
        head_lr,
        motion_lr,
        len(lora_decay),
        len(lora_no_decay),
        len(head_decay),
        len(head_no_decay),
    )
    return optimizer, base_lrs


def build_scheduler(
    optimizer: AdamW,
    cfg: dict,
    n_epochs: int,
    warmup_epochs: int,
) -> Optional[Union[CosineAnnealingLR, StepLR]]:
    sched_type = str(cfg.get("scheduler_type", "cosine")).lower()
    if sched_type in ("none", "off", "disabled"):
        log.info("LR scheduler: disabled")
        return None

    steps = max(1, int(n_epochs) - int(warmup_epochs))

    if sched_type == "cosine":
        sch = CosineAnnealingLR(optimizer, T_max=steps)
        log.info(
            "LR scheduler: CosineAnnealingLR(T_max=%s) stepped once per epoch after warmup",
            steps,
        )
        return sch
    if sched_type == "step":
        step_size = max(1, int(cfg.get("scheduler_step_size", 30)))
        gamma = float(cfg.get("scheduler_gamma", 0.1))
        sch = StepLR(optimizer, step_size=step_size, gamma=gamma)
        log.info(
            "LR scheduler: StepLR(step_size=%s, gamma=%s) stepped per epoch after warmup",
            step_size,
            gamma,
        )
        return sch

    log.warning("Unknown scheduler_type %r; no scheduler", sched_type)
    return None


def count_per_frame_class_histogram(
    dataset: TicThreeStreamSegmentDataset,
    indices: np.ndarray,
    num_classes: int,
) -> List[int]:
    """Sum per-frame labels over windows indexed into ``dataset`` (train-fold slice)."""
    counts = [0] * int(num_classes)
    for i in np.asarray(indices, dtype=np.int64).ravel():
        _, _, _, lab, _, _, _, _ = dataset[int(i)]
        flat = lab.reshape(-1).long()
        for c in range(int(num_classes)):
            counts[c] += int((flat == c).sum().item())
    return counts


def make_cross_entropy_loss(
    cfg: dict, class_counts: List[int], device: torch.device
) -> nn.CrossEntropyLoss:
    """
    ``ce_class_weight`` in ``cfg``: ``balanced`` (default) uses
    ``n_samples / (n_classes * count[c])`` per class; ``none`` is unweighted.
    """
    mode = str(cfg.get("ce_class_weight", "balanced")).lower()
    nc = int(cfg.get("num_classes", 2))
    if len(class_counts) != nc:
        raise ValueError(f"class_counts length {len(class_counts)} != num_classes {nc}")
    if mode in ("none", "off", "0", "false", "no"):
        log.info("CrossEntropyLoss: unweighted (ce_class_weight=%r)", mode)
        return nn.CrossEntropyLoss()
    t = torch.tensor(
        [float(max(c, 1)) for c in class_counts],
        dtype=torch.float32,
        device=device,
    )
    w = t.sum() / (float(nc) * t)
    log.info(
        "CrossEntropyLoss: balanced class weights %s (train-fold per-frame counts %s)",
        [round(x, 4) for x in w.detach().cpu().tolist()],
        class_counts,
    )
    return nn.CrossEntropyLoss(weight=w)


def apply_warmup_learning_rates(
    optimizer: AdamW,
    base_lrs: List[float],
    epoch_0_based: int,
    warmup_epochs: int,
) -> None:
    """
    Linear warmup only: scale each group LR as (epoch+1)/warmup while epoch < warmup.
    After warmup, leave ``param_groups['lr']`` unchanged so the scheduler can decay it.
    """
    w_ep = int(warmup_epochs)
    if w_ep <= 0:
        return
    if epoch_0_based < w_ep:
        factor = float(epoch_0_based + 1) / float(w_ep)
        for g, blr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = blr * factor


def train_one_epoch(model, loader, optimizer, criterion, device, cfg):
    model.train()
    total_loss = 0.0
    n = 0
    use_vit = "vit" in tuple(cfg.get("active_streams", ()))
    for frames, blends, landmarks, labels, _, face_valid, body_pose, _ in tqdm(
        loader, desc="train", leave=False
    ):
        blends = blends.to(device)
        landmarks = landmarks.to(device)
        labels = labels.to(device)
        body_pose = body_pose.to(device)
        if use_vit:
            frames = frames.to(device)
            face_valid = face_valid.to(device)
        else:
            frames = None
            face_valid = None
        optimizer.zero_grad()
        logits = model(
            frame_tensor=frames,
            blend_tensor=blends,
            landmark_tensor=landmarks,
            body_tensor=body_pose,
            vit_face_valid=face_valid,
            per_frame=True,
        )
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
        )
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.numel()
        n += labels.numel()
    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    cfg,
    aggregate_overlapping_frames: Optional[bool] = None,
):
    """
    If ``aggregate_overlapping_frames`` is ``None``, use ``cfg['val_aggregate_overlapping_frames']``.
    Pass ``False`` explicitly when evaluating the **train** loader so positive index oversampling
    is not collapsed by (group_id, frame_index) pooling.
    """
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []
    use_vit = "vit" in tuple(cfg.get("active_streams", ()))
    if aggregate_overlapping_frames is None:
        aggregate = bool(cfg.get("val_aggregate_overlapping_frames", False))
    else:
        aggregate = bool(aggregate_overlapping_frames)
    sum_logits: Dict[Tuple[int, int], torch.Tensor] = {}
    logit_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    label_for_key: Dict[Tuple[int, int], int] = {}

    for frames, blends, landmarks, labels, group_ids, face_valid, body_pose, frame_ix in tqdm(
        loader, desc="val", leave=False
    ):
        blends = blends.to(device)
        landmarks = landmarks.to(device)
        body_pose = body_pose.to(device)
        if use_vit:
            frames = frames.to(device)
            face_valid = face_valid.to(device)
        else:
            frames = None
            face_valid = None
        logits = model(
            frame_tensor=frames,
            blend_tensor=blends,
            landmark_tensor=landmarks,
            body_tensor=body_pose,
            vit_face_valid=face_valid,
            per_frame=True,
        )
        if aggregate:
            B, T, _ = logits.shape
            for b in range(B):
                gid = int(group_ids[b].item())
                for t in range(T):
                    key = (gid, int(frame_ix[b, t].item()))
                    z = logits[b, t].detach().float().cpu()
                    if key not in sum_logits:
                        sum_logits[key] = z.clone()
                    else:
                        sum_logits[key] = sum_logits[key] + z
                    logit_counts[key] += 1
                    lb = int(labels[b, t].item())
                    if key not in label_for_key:
                        label_for_key[key] = lb
                    elif label_for_key[key] != lb:
                        label_for_key[key] = max(label_for_key[key], lb)
        else:
            preds = logits.argmax(dim=-1)
            all_preds.extend(preds.reshape(-1).cpu().numpy().tolist())
            all_labels.extend(labels.reshape(-1).numpy().tolist())

    if aggregate:
        for key in sum_logits:
            mean_log = sum_logits[key] / float(max(logit_counts[key], 1))
            all_preds.append(int(mean_log.argmax().item()))
            all_labels.append(int(label_for_key[key]))

    acc = accuracy_score(all_labels, all_preds) if all_labels else 0.0
    f1 = (
        f1_score(all_labels, all_preds, average="binary", zero_division=0)
        if all_labels
        else 0.0
    )
    return acc, f1, all_labels, all_preds


def build_argparser(add_help: bool = True) -> argparse.ArgumentParser:
    """Shared CLI definition for ``parse_args`` and for ``train_three_stream_balanced`` (parent parser)."""
    p = argparse.ArgumentParser(
        add_help=add_help,
        description=(
            "Train multi-stream fusion: 'body' is required; include at least one of "
            "vit, blend, landmark."
        ),
    )
    p.add_argument(
        "--streams",
        type=str,
        default=None,
        help=(
            "Comma-separated stream names in concat order. Must include 'body' and at least "
            "one of vit, blend, landmark. Example: --streams vit,blend,landmark,body"
        ),
    )
    p.add_argument(
        "--data-root",
        "--segment-root",
        dest="segment_root",
        type=str,
        default=None,
        metavar="DIR",
        help=(
            "Input data root (overrides config ``segment_root``). Holistic: e.g. repo/DATA/output "
            "with <participant>/<video>/cropped_faces/. Legacy: root containing tic/ and non-tic/. "
            "Synonym: --segment-root."
        ),
    )
    p.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        metavar="NAME",
        help=(
            "Subfolder name under ``--output-dir`` (parent). Outputs go to "
            "``{output-dir}/{NAME}/`` (logs, config) and ``.../checkpoints/*.pth``."
        ),
    )
    p.add_argument(
        "--output-dir",
        "--results-dir",
        dest="results_dir",
        type=str,
        default=None,
        metavar="DIR",
        help=(
            "Parent output directory (overrides config ``results_dir``). Each run uses "
            "``{this}/{experiment_name}/`` for logs and JSON, and ``.../checkpoints/`` for .pth. "
            "Synonym: --results-dir."
        ),
    )
    p.add_argument(
        "--annotation-path",
        type=str,
        default=None,
        help="Excel path for tic intervals; omit or empty to use legacy tic/non-tic folders only.",
    )
    p.add_argument(
        "--window-len",
        type=int,
        default=16,
        help="Sliding window length T (frames per sample).",
    )
    p.add_argument(
        "--window-stride",
        type=int,
        default=8,
        help="Stride between window starts on the subsampled frame index axis.",
    )
    p.add_argument(
        "--frame-sample-interval",
        type=int,
        default=1,
        help="Use every k-th frame from the sorted file list (1 = all frames).",
    )
    p.add_argument(
        "--source-video-fps",
        type=float,
        default=None,
        metavar="FPS",
        dest="source_video_fps",
        help=(
            "Seconds axis for Excel labels: t_sec = frame_index / FPS. "
            "Use native video FPS when face_* indices match source frames; "
            "if preprocessing took every k-th frame but saved dense indices (0,1,2,...), "
            "use native_fps/k (e.g. 10 for 30 Hz and k=3). Omit to use config default (often 30)."
        ),
    )
    p.add_argument(
        "--video-root",
        type=str,
        default=None,
        metavar="DIR",
        dest="video_root",
        help=(
            "Raw videos root mirroring holistic output: video_root/<participant>/<video_stem>.mp4 "
            "(same names as under segment_root). With annotation_path, asserts JSON max(frame_index) "
            "timeline vs cv2 video duration (see holistic.data.video_timeline_check)."
        ),
    )
    p.add_argument(
        "--use-approved-only",
        action="store_true",
        help="Only Excel rows with Approved==True count as tic intervals.",
    )
    p.add_argument(
        "--legacy-labels",
        action="store_true",
        help="Do not load annotation Excel; use legacy tic/non-tic folder names as segment labels.",
    )
    p.add_argument(
        "--val-freq",
        type=int,
        default=10,
        help="Validate every N epochs (default from config; last epoch always runs val).",
    )
    p.add_argument(
        "--save-freq",
        type=int,
        default=20,
        help="Save checkpoint every N epochs (0=off; default from config).",
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=None,
        metavar="N",
        help="Training epochs per fold (default from config, e.g. 50).",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=16,
        dest="batch_size",
        metavar="N",
        help="DataLoader batch size (default from config).",
    )
    p.add_argument(
        "--lr",
        type=float,
        default=None,
        metavar="LR",
        dest="lr",
        help=(
            "Learning rate for the **head** optimizer group (TCNs, classifier, MotionPatches ViT "
            "non-LoRA weights; also sets ``cfg['lr']``). Omit to keep ``default_config`` "
            "``head_lr`` / ``lr`` (e.g. 1e-4)."
        ),
    )
    p.add_argument(
        "--motion-lr",
        type=float,
        default=None,
        metavar="LR",
        dest="motion_lr",
        help=(
            "Learning rate for **LoRA** parameters (crop ViT PEFT, MotionPatches timm LoRA when on). "
            "Omit for config ``motion_lr`` (e.g. 1e-5)."
        ),
    )
    p.add_argument(
        "--warmup-epochs",
        type=int,
        default=None,
        metavar="N",
        dest="warmup_epochs",
        help=(
            "Linear LR warmup for ``warmup_epochs`` first epochs (scale LR by (epoch+1)/N). "
            "0 = off. Omit to use config default (e.g. 10)."
        ),
    )
    p.add_argument(
        "--k-folds",
        type=int,
        default=4,
        metavar="K",
        dest="k_folds",
        help="Cross-validation fold count (>=2; default from config).",
    )
    p.add_argument(
        "--num-workers",
        type=int,
        default=4,
        metavar="N",
        dest="num_workers",
        help=(
            "DataLoader worker processes (CPU-side prefetch; default from config, often 0). "
            "Typical on Linux with one GPU: 4–8. Ignored value is clamped to >=0."
        ),
    )
    p.add_argument(
        "--preload-windows",
        action="store_true",
        help=(
            "Load every sliding window into RAM once (blend/landmark/body only; needs vit stream off "
            "so RGB is not loaded). Speeds HDD-bound training; K-fold reuses the same in-memory dataset."
        ),
    )
    p.add_argument(
        "--motion-weak-augment",
        action="store_true",
        dest="motion_weak_augment",
        help=(
            "Train loader only: add small Gaussian noise to xyz (first 3 channels) of face landmark "
            "and body pose tensors after loading. See --motion-augment-noise-std."
        ),
    )
    p.add_argument(
        "--motion-augment-noise-std",
        type=float,
        default=0.005,
        metavar="SIGMA",
        dest="motion_augment_noise_std",
        help=(
            "Std dev for xyz noise when --motion-weak-augment is set (default 0.005; MediaPipe coords "
            "are typically order 1). Ignored when augment is off."
        ),
    )
    p.add_argument(
        "--excel-all-tic-types",
        action="store_true",
        help=(
            "Use every Excel row with valid timestamps as possible tic intervals (including Vocal Tic). "
            "Default: only rows whose Tic type is Motor Tic or Complex Tic (see config excel_positive_tic_types)."
        ),
    )
    p.add_argument(
        "--no-balanced-ce-class-weights",
        action="store_true",
        dest="no_balanced_ce_class_weights",
        help="Disable per-fold balanced CrossEntropy weights (use uniform class weights).",
    )
    p.add_argument(
        "--val-aggregate-overlapping-frames",
        action="store_true",
        dest="val_aggregate_overlapping_frames",
        help=(
            "Pool val logits per (group_id, frame_index): mean logits across windows covering the "
            "same physical frame, then argmax — one row per frame in metrics (no extra deps)."
        ),
    )
    p.add_argument(
        "--motion-patches-lora",
        action="store_true",
        dest="motion_patches_use_lora",
        help=(
            "Apply PEFT LoRA to timm MotionPatches ViTs on face (landmark) and body streams: "
            "target_modules qkv, proj; freeze pretrained backbone (same idea as "
            "youtube_body/motion_vit_processor/motion_patches_trainer). Requires ``peft``. "
            "Adapter params match ``lora`` in optimizer grouping → use ``motion_lr``."
        ),
    )
    p.add_argument(
        "--motion-patches-lora-r",
        type=int,
        default=8,
        metavar="R",
        dest="motion_patches_lora_r",
        help="LoRA rank for MotionPatches ViTs (with --motion-patches-lora). Default 8.",
    )
    p.add_argument(
        "--motion-patches-lora-alpha",
        type=int,
        default=32,
        metavar="A",
        dest="motion_patches_lora_alpha",
        help="LoRA alpha for MotionPatches ViTs. Default 32.",
    )
    p.add_argument(
        "--motion-patches-lora-dropout",
        type=float,
        default=0.1,
        metavar="D",
        dest="motion_patches_lora_dropout",
        help="LoRA dropout on MotionPatches ViTs. Default 0.1.",
    )
    return p


def parse_args():
    return build_argparser().parse_args()


def apply_cli_args_to_cfg(cfg: dict, args: argparse.Namespace) -> None:
    """Apply Namespace from ``build_argparser()`` onto ``cfg`` (mutates ``cfg``)."""
    if args.streams:
        streams = tuple(s.strip() for s in args.streams.split(",") if s.strip())
        valid = {"vit", "blend", "landmark", "body"}
        for s in streams:
            if s not in valid:
                raise SystemExit(f"Invalid stream {s!r}; choose from {sorted(valid)}")
        cfg["active_streams"] = streams
        log.info("active_streams (from CLI) = %s", cfg["active_streams"])
    if args.segment_root:
        cfg["segment_root"] = args.segment_root
    if args.experiment_name is not None:
        name = args.experiment_name.strip()
        if not name:
            raise SystemExit("--experiment-name cannot be empty")
        cfg["experiment_name"] = name
        log.info("experiment_name (from CLI) = %s", name)
    if args.results_dir:
        cfg["results_dir"] = args.results_dir
        log.info("results_dir (from CLI) = %s", cfg["results_dir"])
    if args.annotation_path is not None:
        cfg["annotation_path"] = args.annotation_path or None
    if args.window_len is not None:
        cfg["window_len"] = args.window_len
    if args.window_stride is not None:
        cfg["window_stride"] = args.window_stride
    if args.frame_sample_interval is not None:
        cfg["frame_sample_interval"] = args.frame_sample_interval
    if args.source_video_fps is not None:
        v = float(args.source_video_fps)
        if v <= 0:
            raise SystemExit("--source-video-fps must be positive")
        cfg["source_video_fps"] = v
        log.info("source_video_fps (from CLI) = %s", v)
    vr = getattr(args, "video_root", None)
    if vr is not None:
        cfg["video_root"] = str(vr).strip() or None
        if cfg["video_root"]:
            log.info("video_root (from CLI) = %s", cfg["video_root"])
    if args.use_approved_only:
        cfg["use_approved_only"] = True
    if args.legacy_labels:
        cfg["annotation_path"] = None
        if cfg["segment_root"].endswith("output") or "output" in cfg["segment_root"]:
            log.warning(
                "legacy-labels: ensure segment_root points to cropped_faces with tic/non-tic folders."
            )
    if args.val_freq is not None:
        cfg["val_freq"] = max(1, args.val_freq)
    if args.save_freq is not None:
        cfg["save_freq"] = max(0, args.save_freq)
    if args.epochs is not None:
        cfg["epochs"] = max(1, int(args.epochs))
        log.info("epochs (from CLI) = %s", cfg["epochs"])
    if args.batch_size is not None:
        cfg["batch_size"] = max(1, int(args.batch_size))
        log.info("batch_size (from CLI) = %s", cfg["batch_size"])
    if getattr(args, "lr", None) is not None:
        v = float(args.lr)
        if v <= 0:
            raise SystemExit("--lr must be positive")
        cfg["lr"] = v
        cfg["head_lr"] = v
        log.info("lr / head_lr (from CLI) = %s", v)
    if getattr(args, "motion_lr", None) is not None:
        mv = float(args.motion_lr)
        if mv <= 0:
            raise SystemExit("--motion-lr must be positive")
        cfg["motion_lr"] = mv
        log.info("motion_lr (from CLI) = %s", mv)
    if getattr(args, "warmup_epochs", None) is not None:
        wu = max(0, int(args.warmup_epochs))
        cfg["warmup_epochs"] = wu
        log.info("warmup_epochs (from CLI) = %s", wu)
    if args.k_folds is not None:
        k = int(args.k_folds)
        if k < 2:
            raise SystemExit("--k-folds must be >= 2")
        cfg["k_folds"] = k
        log.info("k_folds (from CLI) = %s", k)
    if args.num_workers is not None:
        cfg["num_workers"] = max(0, int(args.num_workers))
        log.info("num_workers (from CLI) = %s", cfg["num_workers"])
    if args.preload_windows:
        cfg["preload_windows_to_ram"] = True
        log.info("preload_windows_to_ram=True (from CLI)")
    if getattr(args, "motion_weak_augment", False):
        cfg["motion_weak_augment"] = True
        log.info("motion_weak_augment=True (from CLI)")
    mas = float(getattr(args, "motion_augment_noise_std", 0.005))
    if mas < 0:
        raise SystemExit("--motion-augment-noise-std must be >= 0")
    cfg["motion_augment_noise_std"] = mas
    if cfg.get("motion_weak_augment"):
        log.info("motion_augment_noise_std (from CLI) = %s", mas)
    if args.excel_all_tic_types:
        cfg["excel_positive_tic_types"] = None
        log.info("excel_positive_tic_types cleared (from CLI): all Tic type rows used for labels")
    if args.no_balanced_ce_class_weights:
        cfg["ce_class_weight"] = "none"
        log.info("ce_class_weight=none (from CLI)")
    if getattr(args, "val_aggregate_overlapping_frames", False):
        cfg["val_aggregate_overlapping_frames"] = True
        log.info("val_aggregate_overlapping_frames=True (from CLI)")

    r_mp = int(getattr(args, "motion_patches_lora_r", 8))
    if r_mp < 1:
        raise SystemExit("--motion-patches-lora-r must be >= 1")
    cfg["motion_patches_lora_r"] = r_mp
    cfg["motion_patches_lora_alpha"] = int(getattr(args, "motion_patches_lora_alpha", 32))
    cfg["motion_patches_lora_dropout"] = float(
        getattr(args, "motion_patches_lora_dropout", 0.1)
    )
    cfg["motion_patches_use_lora"] = bool(
        getattr(args, "motion_patches_use_lora", False)
    )
    if cfg["motion_patches_use_lora"]:
        log.info(
            "motion_patches_use_lora=True | r=%s alpha=%s dropout=%s (timm face+body ViTs)",
            cfg["motion_patches_lora_r"],
            cfg["motion_patches_lora_alpha"],
            cfg["motion_patches_lora_dropout"],
        )

    cfg["active_streams"] = validate_active_streams(tuple(cfg["active_streams"]))
    cfg["load_rgb_frames"] = "vit" in cfg["active_streams"]


def main():
    args = parse_args()
    cfg = default_config()
    apply_cli_args_to_cfg(cfg, args)

    resolve_run_paths(cfg)

    set_seed(cfg["seed"])
    os.makedirs(cfg["checkpoints_dir"], exist_ok=True)
    train_log_path = attach_results_file_logger(cfg["run_dir"])
    log.info("Training log file: %s", train_log_path)

    if cfg.get("annotation_path"):
        try:
            import pandas as pd
            from holistic.data.utils import tic_annotation as tic_ann

            totals, nrows = tic_ann.excel_interval_duration_by_tic_type(
                cfg["annotation_path"],
                bool(cfg.get("use_approved_only", False)),
                pd,
            )
            parts = ", ".join(
                f"{k}={v:.2f}s"
                for k, v in sorted(totals.items(), key=lambda kv: -kv[1])
            )
            log.info(
                "Excel duration by Tic type (%s rows after Approved filter): %s",
                nrows,
                parts,
            )
            ptypes = cfg.get("excel_positive_tic_types")
            if ptypes:
                tu = tuple(ptypes)
                pos_s = sum(float(totals.get(t, 0.0)) for t in tu)
                all_s = float(sum(totals.values()))
                pct = 100.0 * pos_s / all_s if all_s > 0 else 0.0
                log.info(
                    "Training tic intervals: only Tic type in %s → %.2f s annotated "
                    "(%.1f%% of total annotated time in sheet).",
                    list(tu),
                    pos_s,
                    pct,
                )
        except Exception as e:
            log.warning("Could not summarize Excel Tic type durations: %s", e)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_concise_run_settings(cfg, device)
    save_training_config_json(cfg)

    from holistic.data.video_timeline_check import run_video_timeline_check_if_configured

    run_video_timeline_check_if_configured(cfg, log)

    full_ds = TicThreeStreamSegmentDataset(mode="train", **_dataset_kwargs(cfg))
    n_win = len(full_ds)
    require_windows_for_cv(n_win, str(cfg["segment_root"]), cfg)
    groups = np.array([full_ds.sample_group_id(i) for i in range(n_win)])
    log.info(
        "Dataset: %s sliding windows from %s source groups (videos/segments). "
        "W=%s stride=%s frame_interval=%s (source timeline %s Hz)",
        n_win,
        len(np.unique(groups)),
        _window_len(cfg),
        cfg.get("window_stride", 8),
        cfg.get("frame_sample_interval", 1),
        cfg.get("source_video_fps", 30.0),
    )
    split_iter, k_folds_effective = build_cv_split_indices(
        groups, n_win, cfg["k_folds"], cfg["seed"]
    )
    log.info(
        "val_freq=%s save_freq=%s (save_freq 0 = periodic checkpoints off; "
        "best_fold_*.pth still saved under checkpoints/)",
        max(1, int(cfg.get("val_freq", 1))),
        max(0, int(cfg.get("save_freq", 0))),
    )

    fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(split_iter):
        log.info("Fold %s / %s", fold + 1, k_folds_effective)
        shared_ds = full_ds if cfg.get("preload_windows_to_ram") else None
        train_loader, val_loader = get_fold_loaders(
            cfg, train_idx, val_idx, shared_preloaded_ds=shared_ds
        )
        class_counts = count_per_frame_class_histogram(
            full_ds, train_idx, int(cfg["num_classes"])
        )
        n_pf = max(1, sum(class_counts))
        log.info(
            "Train-fold per-frame labels: class_counts=%s (pos_frac=%.5f)",
            class_counts,
            class_counts[1] / n_pf if len(class_counts) > 1 else 0.0,
        )
        criterion = make_cross_entropy_loss(cfg, class_counts, device)
        model = build_model(cfg, device)
        optimizer, base_lrs = build_optimizer(model, cfg)
        warmup_epochs = max(0, int(cfg.get("warmup_epochs", 0)))
        n_epochs = int(cfg["epochs"])
        scheduler = build_scheduler(optimizer, cfg, n_epochs, warmup_epochs)
        best_f1 = 0.0
        best_state = None
        y_true, y_pred = [], []
        val_freq = max(1, int(cfg.get("val_freq", 1)))
        save_freq = max(0, int(cfg.get("save_freq", 0)))
        for epoch in range(1, n_epochs + 1):
            apply_warmup_learning_rates(
                optimizer, base_lrs, epoch - 1, warmup_epochs
            )
            tr_loss = train_one_epoch(
                model, train_loader, optimizer, criterion, device, cfg
            )
            run_val = (epoch % val_freq == 0) or (epoch == n_epochs)
            if run_val:
                acc, f1, y_true, y_pred = evaluate(model, val_loader, device, cfg)
                lr_log = optimizer.param_groups[0]["lr"]
                log.info(
                    "Epoch %s | train_loss=%.4f | val_acc=%.4f | val_f1=%.4f | lr[0]=%.2e",
                    epoch,
                    tr_loss,
                    acc,
                    f1,
                    lr_log,
                )
                if f1 >= best_f1:
                    best_f1 = f1
                    best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            else:
                log.info(
                    "Epoch %s | train_loss=%.4f | val skipped (val_freq=%s) | lr[0]=%.2e",
                    epoch,
                    tr_loss,
                    val_freq,
                    optimizer.param_groups[0]["lr"],
                )

            if scheduler is not None and (
                warmup_epochs == 0 or epoch > warmup_epochs
            ):
                scheduler.step()

            if save_freq > 0 and epoch % save_freq == 0:
                periodic_path = os.path.join(
                    cfg["checkpoints_dir"],
                    f"fold_{fold + 1}_epoch_{epoch}.pth",
                )
                torch.save(
                    {
                        "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "epoch": epoch,
                        "fold": fold + 1,
                        "config": cfg,
                    },
                    periodic_path,
                )
                log.info("Saved periodic checkpoint %s", periodic_path)
        if best_state is not None:
            model.load_state_dict(best_state)
        acc, f1, y_true, y_pred = evaluate(model, val_loader, device, cfg)
        fold_metrics.append((acc, f1))
        rep = classification_report(y_true, y_pred, digits=4)
        log.info(
            "Fold %s/%s FINAL val (best checkpoint reloaded): acc=%.4f f1=%.4f",
            fold + 1,
            k_folds_effective,
            acc,
            f1,
        )
        log.info("Fold %s/%s classification_report:\n%s", fold + 1, k_folds_effective, rep)
        ckpt_path = os.path.join(
            cfg["checkpoints_dir"], f"best_fold_{fold + 1}.pth"
        )
        torch.save(
            {"model_state_dict": best_state, "config": cfg},
            ckpt_path,
        )
        log.info("Saved %s", ckpt_path)
        print(rep)

    mean_acc = float(np.mean([m[0] for m in fold_metrics]))
    mean_f1 = float(np.mean([m[1] for m in fold_metrics]))
    log.info("Mean val acc=%.4f | mean val f1=%.4f", mean_acc, mean_f1)


if __name__ == "__main__":
    main()
