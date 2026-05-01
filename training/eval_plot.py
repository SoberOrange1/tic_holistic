#!/usr/bin/env python3
"""
Plot validation confusion matrix and binary ROC from a finished three-stream run.

Loads ``training_config.json``, rebuilds the K-fold val split, loads ``best_fold_{k}.pth``,
and runs ``gather_val_labels_preds_and_tic_probs`` (same as balanced training val).
Always evaluates **all folds** and writes all-fold summary figures:

* one combined confusion-matrix figure (subplots by fold), and
* one ROC overlay figure (all folds in one plot),

for each selected eval mode.

**Eval modes** (``--eval-modes``):

* **frame** — Pool logits per ``(group_id, frame_index)`` then predict (one row per physical
  frame; overlapping windows merged). Matches ``val_aggregate_overlapping_frames=True``.
* **window** — No pooling: every time step in every val window is a separate row (overlapping
  frames counted multiple times). Matches ``val_aggregate_overlapping_frames=False``.
* **config** — Use ``aggregate_overlapping_frames=None`` so behavior follows
  ``cfg['val_aggregate_overlapping_frames']`` (training parity for that flag).
* **both** — Default: run **frame** and **window** and write one summary PNG pair per mode.

Usage (from repo root)::

    python -m holistic.training.plot_val_confusion_roc \\
        --config results/BLB_15/training_config.json

    python -m holistic.training.plot_val_confusion_roc \\
        --config results/BLB_15/training_config.json --eval-modes window

    python -m holistic.training.plot_val_confusion_roc \\
        --config results/BLB_15/training_config.json \\
        --checkpoint results/BLB_15/checkpoints

    python -m holistic.training.plot_val_confusion_roc \\
        --config results/BLB_15/training_config.json \\
        --checkpoint results/BLB_15/checkpoints/fold_1_epoch_80.pth
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Subset

from holistic.data.dataset import TicThreeStreamSegmentDataset
from holistic.training import train_three_stream as tts
from holistic.training.train_three_stream_balanced import (
    gather_val_labels_preds_and_tic_probs,
)


def _normalize_eval_modes(spec: str) -> List[str]:
    """
    Return a list of eval keys: frame | window | config.

    ``both`` expands to frame + window. Comma/space-separated lists are allowed
    (e.g. ``frame,window``). Order is preserved; duplicates removed.
    """
    parts = [p.strip().lower() for p in spec.replace(",", " ").split() if p.strip()]
    if not parts:
        raise SystemExit("--eval-modes must not be empty")
    if parts == ["both"]:
        parts = ["frame", "window"]
    allowed = {"frame", "window", "config"}
    for p in parts:
        if p not in allowed:
            raise SystemExit(
                f"--eval-modes: unknown token {p!r}; use frame, window, config, both, "
                "or comma-separated (e.g. frame,window)."
            )
    out: List[str] = []
    for p in parts:
        if p not in out:
            out.append(p)
    return out


def _aggregate_flag_for_mode(mode: str) -> Optional[bool]:
    if mode == "frame":
        return True
    if mode == "window":
        return False
    if mode == "config":
        return None
    raise ValueError(mode)


def _file_suffix_for_mode(mode: str) -> str:
    return {"frame": "frame", "window": "window", "config": "cfg"}[mode]


def _load_cfg(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise SystemExit(f"Config must be a JSON object: {path}")
    streams = cfg.get("active_streams")
    if streams is not None:
        cfg["active_streams"] = tuple(streams)
    cfg["load_rgb_frames"] = "vit" in cfg["active_streams"]
    tts.resolve_run_paths(cfg)
    return cfg


def _val_loader_for_fold(
    cfg: dict,
    full_ds: TicThreeStreamSegmentDataset,
    val_idx: Any,
) -> DataLoader:
    nw = max(0, int(cfg.get("num_workers", 0)))
    pin_memory = bool(cfg.get("pin_memory", True)) and torch.cuda.is_available()
    persistent_workers = nw > 0
    bs = max(1, int(cfg.get("batch_size", 8)))
    shared = full_ds if cfg.get("preload_windows_to_ram") else None
    if shared is not None:
        ds = shared
    else:
        ds = TicThreeStreamSegmentDataset(mode="val", **tts._dataset_kwargs(cfg))
    return DataLoader(
        Subset(ds, val_idx),
        batch_size=bs,
        shuffle=False,
        num_workers=nw,
        collate_fn=tts.collate_three_stream,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )


def _plot_confusion(
    y_true: List[int],
    y_pred: List[int],
    out_path: str,
    title: str,
) -> None:
    labels = [0, 1]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["non-tic", "tic"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_roc(
    y_true: List[int],
    y_score: List[float],
    out_path: str,
    title: str,
) -> Optional[float]:
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    if yt.size == 0:
        return None
    if np.unique(yt).size < 2:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.text(
            0.5,
            0.5,
            "ROC skipped:\nonly one class in y_true",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return None
    fpr, tpr, _ = roc_curve(yt, ys)
    roc_auc = auc(fpr, tpr)
    auc_sk = float(roc_auc_score(yt, ys))
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"ROC (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title + f" | sklearn roc_auc_score={auc_sk:.4f}")
    ax.legend(loc="lower right")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return auc_sk


def _plot_multi_fold_roc(
    fold_curves: Sequence[Tuple[int, List[int], List[float]]],
    out_path: str,
    title: str,
) -> None:
    """Overlay ROC curves from multiple folds in one figure."""
    fig, ax = plt.subplots(figsize=(7, 6))
    n_plotted = 0
    for fold_one_based, y_true, y_score in fold_curves:
        yt = np.asarray(y_true, dtype=np.int32)
        ys = np.asarray(y_score, dtype=np.float64)
        if yt.size == 0 or np.unique(yt).size < 2:
            continue
        fpr, tpr, _ = roc_curve(yt, ys)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=1.8, label=f"Fold {fold_one_based} (AUC={roc_auc:.4f})")
        n_plotted += 1

    if n_plotted == 0:
        ax.text(
            0.5,
            0.5,
            "No fold has both classes in y_true.\nCannot draw combined ROC.",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    else:
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.legend(loc="lower right")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_multi_fold_confusion(
    fold_confusions: Sequence[Tuple[int, List[int], List[int]]],
    out_path: str,
    title: str,
) -> None:
    """Plot one confusion-matrix subplot per fold in a single figure."""
    n = len(fold_confusions)
    if n == 0:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No folds to plot.", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return

    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(4.2 * ncols, 3.8 * nrows),
        squeeze=False,
    )
    labels = [0, 1]
    display_labels = ["non-tic", "tic"]

    for i, (fold_one_based, y_true, y_pred) in enumerate(fold_confusions):
        r, c = divmod(i, ncols)
        ax = axes[r][c]
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
        disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
        ax.set_title(f"Fold {fold_one_based}")

    for j in range(n, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r][c].axis("off")

    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _run_one_fold(
    cfg: dict,
    full_ds: TicThreeStreamSegmentDataset,
    val_idx: Any,
    k_eff: int,
    fold_one_based: int,
    ckpt_path: str,
    device: torch.device,
    out_dir: str,
    eval_modes: Sequence[str],
) -> Dict[str, Tuple[List[int], List[int], List[float]]]:
    fold0 = fold_one_based - 1
    if fold0 < 0 or fold0 >= k_eff:
        raise SystemExit(f"--fold must be in 1..{k_eff}, got {fold_one_based}")

    if not os.path.isfile(ckpt_path):
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")

    val_loader = _val_loader_for_fold(cfg, full_ds, val_idx)
    model = tts.build_model(cfg, device)
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
    sd = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(sd, strict=True)
    model.eval()

    os.makedirs(out_dir, exist_ok=True)
    tag = f"fold{fold_one_based}"
    mode_outputs: Dict[str, Tuple[List[int], List[int], List[float]]] = {}

    for mode in eval_modes:
        aggregate = _aggregate_flag_for_mode(mode)
        y_true, y_pred, y_score = gather_val_labels_preds_and_tic_probs(
            model,
            val_loader,
            device,
            cfg,
            aggregate_overlapping_frames=aggregate,
        )
        sfx = _file_suffix_for_mode(mode)
        if aggregate is None:
            agg_on = bool(cfg.get("val_aggregate_overlapping_frames", False))
            agg_lbl = f"cfg val_aggregate={agg_on}"
        else:
            agg_lbl = "pool (group,frame)" if aggregate else "flat B×T per window"
        base_title = f"Val fold {fold_one_based}/{k_eff} | {mode}: {agg_lbl}"

        auc_v = roc_auc_score(np.asarray(y_true, dtype=np.int32), np.asarray(y_score, dtype=np.float64)) if len(set(y_true)) > 1 else None

        print(f"Fold {fold_one_based} [{mode}] n={len(y_true)} | {base_title}")
        if auc_v is not None:
            print(f"  roc_auc_score (tic prob) = {auc_v:.6f}")
        mode_outputs[mode] = (y_true, y_pred, y_score)
    return mode_outputs


def _resolve_fold_checkpoint(
    checkpoint_arg: Optional[str],
    default_ckpt_dir: str,
    fold_one_based: int,
    epoch: Optional[int] = None,
) -> str:
    """
    Resolve a checkpoint path for one fold.

    - If ``checkpoint_arg`` is a ``.pth`` file, use it directly.
    - If it is a directory (or omitted -> ``default_ckpt_dir``), prefer:
      - when ``epoch`` is provided: ``fold_{fold}_epoch_{epoch}.pth``
      - otherwise: ``best_fold_{fold}.pth``, then latest ``fold_{fold}_epoch_*.pth``.
    """
    base = checkpoint_arg or default_ckpt_dir
    if os.path.isfile(base):
        return base
    if not os.path.isdir(base):
        raise SystemExit(f"Checkpoint path is neither a file nor a directory: {base}")

    if epoch is not None:
        epoch = int(epoch)
        target = os.path.join(base, f"fold_{fold_one_based}_epoch_{epoch}.pth")
        if os.path.isfile(target):
            return target
        raise SystemExit(
            f"--epoch={epoch} but checkpoint not found for fold {fold_one_based}: {target}"
        )

    best_path = os.path.join(base, f"best_fold_{fold_one_based}.pth")
    if os.path.isfile(best_path):
        return best_path

    pat = os.path.join(base, f"fold_{fold_one_based}_epoch_*.pth")
    candidates = glob.glob(pat)
    if candidates:
        rx = re.compile(rf"fold_{fold_one_based}_epoch_(\d+)\.pth$")

        def _epoch_num(p: str) -> int:
            m = rx.search(os.path.basename(p))
            return int(m.group(1)) if m else -1

        return max(candidates, key=_epoch_num)

    raise SystemExit(
        f"No checkpoint found for fold {fold_one_based} under {base!r}. "
        f"Expected best_fold_{fold_one_based}.pth or fold_{fold_one_based}_epoch_*.pth."
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Plot validation confusion matrix + ROC from training_config.json and best_fold weights."
        )
    )
    p.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to training_config.json from the run (e.g. results/BLB_15/training_config.json).",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for PNGs (default: <run_dir>/plots).",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help=(
            "Checkpoint path control. "
            "If a directory: auto-pick best_fold_k.pth, else latest fold_k_epoch_*.pth per fold. "
            "If a .pth file: use this exact checkpoint for all folds."
        ),
    )
    p.add_argument(
        "--epoch",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Use fold-specific periodic checkpoints at this epoch for all folds: "
            "fold_<k>_epoch_<N>.pth. Works with checkpoint directories "
            "(--checkpoint DIR or config checkpoints_dir)."
        ),
    )
    p.add_argument(
        "--eval-modes",
        type=str,
        default="both",
        metavar="SPEC",
        help=(
            "Which val metrics to plot. "
            "frame = one row per physical frame (mean logits over overlapping windows); "
            "window = every (window,time) position (no merge); "
            "config = follow cfg val_aggregate_overlapping_frames; "
            "both = frame and window (default). "
            "Combine with commas, e.g. frame,config."
        ),
    )
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "cpu"),
        help="Device for inference.",
    )
    args = p.parse_args()

    cfg_path = os.path.normpath(args.config)
    if not os.path.isfile(cfg_path):
        raise SystemExit(f"--config not found: {cfg_path}")

    cfg = _load_cfg(cfg_path)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    eval_modes = _normalize_eval_modes(args.eval_modes)

    out_dir = args.output_dir or os.path.join(cfg["run_dir"], "plots")
    checkpoint_arg = args.checkpoint
    epoch_arg = args.epoch

    print(f"Device: {device}", file=sys.stderr)
    print(f"segment_root: {cfg.get('segment_root')}", file=sys.stderr)
    print(f"Output dir: {out_dir}", file=sys.stderr)
    print(f"checkpoint: {checkpoint_arg}", file=sys.stderr)
    print(f"epoch: {epoch_arg}", file=sys.stderr)
    print(f"eval_modes: {eval_modes}", file=sys.stderr)

    full_ds = TicThreeStreamSegmentDataset(mode="train", **tts._dataset_kwargs(cfg))
    n_win = len(full_ds)
    tts.require_windows_for_cv(n_win, str(cfg["segment_root"]), cfg)
    groups = np.array([full_ds.sample_group_id(i) for i in range(n_win)])
    split_iter, k_eff = tts.build_cv_split_indices(
        groups, n_win, int(cfg["k_folds"]), int(cfg["seed"])
    )
    split_list = list(split_iter)
    if len(split_list) != k_eff:
        raise SystemExit(f"Internal split count mismatch: {len(split_list)} vs k_eff={k_eff}")
    default_ckpt_dir = str(cfg["checkpoints_dir"])
    if epoch_arg is not None and int(epoch_arg) < 1:
        raise SystemExit("--epoch must be >= 1")
    if checkpoint_arg and os.path.isfile(checkpoint_arg):
        if epoch_arg is not None:
            print(
                "Warning: --epoch is ignored because --checkpoint points to a single .pth file.",
                file=sys.stderr,
            )
        print(
            "Using one explicit .pth for all folds (val splits still differ by fold).",
            file=sys.stderr,
        )

    per_mode_curves: Dict[str, List[Tuple[int, List[int], List[float]]]] = {
        m: [] for m in eval_modes
    }
    per_mode_confusions: Dict[str, List[Tuple[int, List[int], List[int]]]] = {
        m: [] for m in eval_modes
    }
    for fold_1 in range(1, k_eff + 1):
        _, val_idx = split_list[fold_1 - 1]
        ckpt_path = _resolve_fold_checkpoint(
            checkpoint_arg, default_ckpt_dir, fold_1, epoch=epoch_arg
        )
        print(f"Fold {fold_1}: checkpoint={ckpt_path}", file=sys.stderr)
        mode_outputs = _run_one_fold(
            cfg,
            full_ds,
            val_idx,
            k_eff,
            fold_1,
            ckpt_path,
            device,
            out_dir,
            eval_modes,
        )
        for mode in eval_modes:
            y_true, y_pred, y_score = mode_outputs[mode]
            per_mode_confusions[mode].append((fold_1, y_true, y_pred))
            per_mode_curves[mode].append((fold_1, y_true, y_score))

    for mode in eval_modes:
        sfx = _file_suffix_for_mode(mode)
        cm_out_path = os.path.join(out_dir, f"val_confusion_matrix_all_folds_{sfx}.png")
        out_path = os.path.join(out_dir, f"val_roc_curve_all_folds_{sfx}.png")
        _plot_multi_fold_confusion(
            per_mode_confusions[mode],
            cm_out_path,
            f"Validation confusion matrices across folds | mode={mode}",
        )
        _plot_multi_fold_roc(
            per_mode_curves[mode],
            out_path,
            f"Validation ROC overlay across folds | mode={mode}",
        )
        print(
            f"All-fold summary [{mode}] saved:\n"
            f"  {cm_out_path}\n"
            f"  {out_path}"
        )


if __name__ == "__main__":
    main()
