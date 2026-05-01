#!/usr/bin/env python3
"""
Three-stream training with **train-only** index list shaping (no random drop of pure-negative
windows).

**Pure-negative window:** every frame in the window is non-tic. Such windows are **always** kept
(same as positive-touching windows). Optional **``--train-positive-window-repeat R``** duplicates
only indices whose window has ≥1 tic frame (``R`` copies in the train list).

Validation uses the **full** fold ``val_idx`` (same as ``train_three_stream``). Training uses
``Subset(full_ds, train_work)`` built from the full train-fold index list after positive repeat
only.

Run from repo root::

    python -m holistic.training.train_three_stream_balanced \\
        --experiment-name BLB_balanced --source-video-fps 10

**Balanced CE:** class weights use the **effective train index list** per-frame histogram
(all pure-negative windows + ``--train-positive-window-repeat`` oversampling), i.e. the same
windows the ``DataLoader`` sees (duplicate indices contribute multiple times).

**Train metrics:** optional ``--train-metrics-every-n-epochs`` logs train acc & F1 on the
**current** train loader.

**Val metrics (this script only):** after each val pass, logs **accuracy**, **tic F1**, **tic
precision / recall**, **specificity** (TN/(TN+FP)), and pooled **n_samples** (same definition as
``tts.evaluate``: aggregated frames when ``val_aggregate_overlapping_frames`` is on).

**Val ranking (balanced only):** logs **PR-AUC** (average precision, tic positive) and
**recall@min_precision** (max recall among thresholds with precision ≥ floor; default floor
**0.5** — at least half of predicted tics should be true tics at that operating point). Choose
best checkpoint / early stopping via ``--balanced-selection-metric`` (``pr_auc`` default,
``f1``, or ``recall_at_precision``). Train metrics never drive selection.
"""
from __future__ import annotations

import argparse
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from holistic.data.dataset import TicThreeStreamSegmentDataset
from holistic.data.motion_weak_augment import maybe_motion_augment_train_subset
from holistic.data.train_window_indices import (
    count_pos_and_pure_negative_windows,
    subsample_train_indices_drop_pure_negative,
)
from holistic.training import train_three_stream as tts


@dataclass
class ValFrameMetrics:
    """Frame-level scores after ``tts.evaluate`` (tic = positive class 1)."""

    n_samples: int
    accuracy: float
    f1_tic: float
    precision_tic: float
    recall_tic: float
    specificity: float


def compute_val_frame_metrics(y_true: List[int], y_pred: List[int]) -> ValFrameMetrics:
    if not y_true:
        return ValFrameMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0))
    prec = float(
        precision_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0)
    )
    rec = float(recall_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
        denom = float(tn + fp)
        spec = float(tn / denom) if denom > 0.0 else 0.0
    else:
        spec = 0.0
    return ValFrameMetrics(
        n_samples=len(y_true),
        accuracy=acc,
        f1_tic=f1,
        precision_tic=prec,
        recall_tic=rec,
        specificity=spec,
    )


@dataclass
class BalancedFoldValSummary:
    """One validation snapshot (hard metrics + probabilistic ranking)."""

    vm: ValFrameMetrics
    pr_auc: float
    recall_at_min_precision: float
    min_precision: float
    selection_metric: str
    selection_value: float


def recall_at_min_precision(
    y_true: List[int],
    y_score: List[float],
    min_precision: float,
) -> float:
    """Max recall among (precision, recall) points on the PR curve with precision ≥ ``min_precision``."""
    if not y_true or min_precision <= 0.0 or min_precision > 1.0:
        return 0.0
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    if yt.max() == yt.min():
        return 0.0
    prec, rec, _ = precision_recall_curve(yt, ys)
    mask = prec >= float(min_precision)
    if not np.any(mask):
        return 0.0
    return float(np.max(rec[mask]))


def pr_auc_binary(y_true: List[int], y_score: List[float]) -> float:
    if not y_true:
        return 0.0
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    if yt.max() == yt.min():
        return 0.0
    return float(average_precision_score(yt, ys))


def selection_scalar(
    cfg: Dict[str, Any],
    vm: ValFrameMetrics,
    pr_auc: float,
    recall_at_p: float,
) -> Tuple[str, float]:
    """Metric used for best checkpoint + early stopping (validation only)."""
    name = str(cfg.get("balanced_selection_metric", "pr_auc")).lower().strip()
    if name == "f1":
        return "f1", float(vm.f1_tic)
    if name in ("pr_auc", "prauc", "average_precision"):
        return "pr_auc", float(pr_auc)
    if name in ("recall_at_precision", "rec_at_p", "recall_at_min_precision"):
        return "recall_at_precision", float(recall_at_p)
    raise ValueError(
        f"balanced_selection_metric must be f1 | pr_auc | recall_at_precision; got {name!r}"
    )


@torch.no_grad()
def gather_val_labels_preds_and_tic_probs(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    cfg: Dict[str, Any],
    aggregate_overlapping_frames: Optional[bool] = None,
) -> Tuple[List[int], List[int], List[float]]:
    """
    Same pooling as ``tts.evaluate`` (optional frame aggregation), plus **tic probability**
    (softmax logit channel 1 after mean-logit pool when aggregated).
    """
    nc = int(cfg.get("num_classes", 2))
    if nc != 2:
        raise ValueError("gather_val_labels_preds_and_tic_probs requires num_classes==2")

    model.eval()
    use_vit = "vit" in tuple(cfg.get("active_streams", ()))
    if aggregate_overlapping_frames is None:
        aggregate = bool(cfg.get("val_aggregate_overlapping_frames", False))
    else:
        aggregate = bool(aggregate_overlapping_frames)

    sum_logits: Dict[Tuple[int, int], torch.Tensor] = {}
    logit_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    label_for_key: Dict[Tuple[int, int], int] = {}

    all_labels: List[int] = []
    all_preds: List[int] = []
    all_scores: List[float] = []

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
            probs = F.softmax(logits.float(), dim=-1)
            pr = probs[..., 1].reshape(-1)
            pred = logits.argmax(dim=-1).reshape(-1)
            lab = labels.reshape(-1)
            all_scores.extend(pr.detach().cpu().numpy().tolist())
            all_preds.extend(pred.detach().cpu().numpy().tolist())
            all_labels.extend(lab.detach().cpu().numpy().tolist())

    if aggregate:
        for key in sum_logits:
            mean_log = sum_logits[key] / float(max(logit_counts[key], 1))
            prob = F.softmax(mean_log, dim=-1)
            sc = float(prob[1].item())
            pred_i = int(mean_log.argmax().item())
            all_scores.append(sc)
            all_preds.append(pred_i)
            all_labels.append(int(label_for_key[key]))

    return all_labels, all_preds, all_scores


def log_val_label_audit(
    full_ds: TicThreeStreamSegmentDataset,
    val_idx: np.ndarray,
    cfg: Dict[str, Any],
    fold_one_based: int,
) -> None:
    """
    Log val-set label counts for sanity checks (matches ``gather_val_labels_preds_and_tic_probs``
    aggregation when ``val_aggregate_overlapping_frames`` is True).
    """
    flat = [0, 0]
    for i in np.asarray(val_idx, dtype=np.int64).ravel():
        lab = full_ds.frame_labels_for_index(int(i))
        for v in lab.reshape(-1).tolist():
            flat[int(v)] += 1
    n_flat = int(sum(flat))
    pos_frac_flat = float(flat[1]) / float(max(n_flat, 1))

    agg_on = bool(cfg.get("val_aggregate_overlapping_frames", False))
    if not agg_on:
        tts.log.info(
            "Val label audit | fold=%s | val_windows=%s | flat_frame_positions "
            "n=%s tic=%s non_tic=%s pos_frac=%.5f | val_aggregate_overlapping_frames=OFF",
            fold_one_based,
            int(np.asarray(val_idx).size),
            n_flat,
            flat[1],
            flat[0],
            pos_frac_flat,
        )
        return

    label_for_key: Dict[Tuple[int, int], int] = {}
    raw_by_key: Dict[Tuple[int, int], set] = defaultdict(set)
    for i in np.asarray(val_idx, dtype=np.int64).ravel():
        ii = int(i)
        gid = int(full_ds.sample_group_id(ii))
        lab = full_ds.frame_labels_for_index(ii)
        s = full_ds.samples[ii]
        frame_indices: List[int] = list(s["frame_indices"])
        if len(frame_indices) != int(lab.numel()):
            tts.log.warning(
                "Val label audit | fold=%s | idx=%s frame_indices vs labels len mismatch %s vs %s",
                fold_one_based,
                ii,
                len(frame_indices),
                int(lab.numel()),
            )
            continue
        for t, fi in enumerate(frame_indices):
            key = (gid, int(fi))
            lb = int(lab[t].item())
            raw_by_key[key].add(lb)
            if key not in label_for_key:
                label_for_key[key] = lb
            elif label_for_key[key] != lb:
                label_for_key[key] = max(label_for_key[key], lb)

    n_keys = len(label_for_key)
    pos_agg = sum(1 for v in label_for_key.values() if v == 1)
    neg_agg = n_keys - pos_agg
    pos_frac_agg = float(pos_agg) / float(max(n_keys, 1))
    n_conflict = sum(1 for s in raw_by_key.values() if len(s) > 1)

    tts.log.info(
        "Val label audit | fold=%s | val_windows=%s | flat_frame_positions "
        "n=%s tic=%s non_tic=%s pos_frac=%.5f || aggregated_unique_(group,frame) "
        "n=%s tic=%s non_tic=%s pos_frac=%.5f | label_disagree_across_windows=%s "
        "(max rule; should be 0 if time-consistent)",
        fold_one_based,
        int(np.asarray(val_idx).size),
        n_flat,
        flat[1],
        flat[0],
        pos_frac_flat,
        n_keys,
        pos_agg,
        neg_agg,
        pos_frac_agg,
        int(n_conflict),
    )


def build_argparser_balanced() -> argparse.ArgumentParser:
    base = tts.build_argparser(add_help=False)
    p = argparse.ArgumentParser(
        parents=[base],
        description=(
            "Same as train_three_stream, plus optional positive-window repeat and val-only metrics. "
            "Pure-negative windows are never dropped. See module docstring."
        ),
    )
    p.add_argument(
        "--train-metrics-every-n-epochs",
        type=int,
        default=1,
        metavar="N",
        dest="train_metrics_every_n_epochs",
        help=(
            "Every N epochs, after training, evaluate on the **current** train loader "
            "and log train_acc / train_f1. Use 0 to disable."
        ),
    )
    p.add_argument(
        "--train-positive-window-repeat",
        type=int,
        default=1,
        metavar="R",
        dest="train_positive_window_repeat",
        help=(
            "Oversample windows that contain ≥1 tic frame: each such index appears R times in "
            "the train Subset list (PyTorch shuffle; no extra sampler framework). Pure-negative "
            "windows appear once each. Default 1 = no repeat. "
            "Balanced CE weights use the per-frame histogram over this expanded list."
        ),
    )
    p.add_argument(
        "--early-stopping-patience",
        type=int,
        default=0,
        metavar="N",
        dest="early_stopping_patience",
        help=(
            "Balanced trainer only: stop a fold after N consecutive **validation** passes with no "
            "improvement in the metric chosen by --balanced-selection-metric (0 = off). "
            "Selection uses **validation only**."
        ),
    )
    p.add_argument(
        "--balanced-selection-metric",
        type=str,
        choices=("f1", "pr_auc", "recall_at_precision"),
        default="pr_auc",
        dest="balanced_selection_metric",
        help=(
            "Metric for best checkpoint + early stopping: pr_auc (PR-AUC / average precision, "
            "tic positive), recall_at_precision (recall where precision≥floor), or f1."
        ),
    )
    p.add_argument(
        "--balanced-min-precision-for-recall",
        type=float,
        default=0.5,
        metavar="P",
        dest="balanced_min_precision_for_recall",
        help=(
            "Precision floor in (0,1] for recall@min_precision (tic as positive). "
            "0.5 (default): at least half of predicted-tic at that threshold are true tics. "
            "Try 0.7 stricter (fewer FP), 0.3 if more FP acceptable for sensitivity."
        ),
    )
    return p


def _build_train_val_loaders_single_dataset(
    cfg: Dict[str, Any],
    full_ds: TicThreeStreamSegmentDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> Tuple[DataLoader, DataLoader]:
    """One ``full_ds`` instance for train+val (shared caches); avoids duplicate dataset scans."""
    nw = max(0, int(cfg["num_workers"]))
    pin_memory = bool(cfg.get("pin_memory", True)) and torch.cuda.is_available()
    persistent_workers = nw > 0
    bs = int(cfg["batch_size"])
    train_subset = Subset(full_ds, train_idx)
    train_loader = DataLoader(
        maybe_motion_augment_train_subset(cfg, train_subset),
        batch_size=bs,
        shuffle=True,
        num_workers=nw,
        collate_fn=tts.collate_three_stream,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        Subset(full_ds, val_idx),
        batch_size=bs,
        shuffle=False,
        num_workers=nw,
        collate_fn=tts.collate_three_stream,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    return train_loader, val_loader


def main() -> None:
    args = build_argparser_balanced().parse_args()
    cfg = tts.default_config()
    tts.apply_cli_args_to_cfg(cfg, args)

    cfg.pop("train_pure_negative_keep_prob_auto", None)
    cfg.pop("train_pure_negative_keep_prob", None)
    cfg.pop("train_pure_negative_keep_prob_effective_fold", None)
    cfg.pop("train_resample_pure_negative_each_epoch", None)

    cfg["train_script"] = "train_three_stream_balanced"

    tm = int(args.train_metrics_every_n_epochs)
    if tm < 0:
        raise SystemExit("--train-metrics-every-n-epochs must be >= 0")
    cfg["train_metrics_every_n_epochs"] = tm

    r_pos = int(args.train_positive_window_repeat)
    if r_pos < 1:
        raise SystemExit("--train-positive-window-repeat must be >= 1")
    cfg["train_positive_window_repeat"] = r_pos

    esp = max(0, int(args.early_stopping_patience))
    cfg["early_stopping_patience"] = esp

    mp = float(args.balanced_min_precision_for_recall)
    if mp <= 0.0 or mp > 1.0:
        raise SystemExit("--balanced-min-precision-for-recall must be in (0, 1]")
    cfg["balanced_min_precision_for_recall"] = mp
    cfg["balanced_selection_metric"] = str(args.balanced_selection_metric).strip().lower()

    tts.resolve_run_paths(cfg)
    tts.set_seed(int(cfg["seed"]))
    os.makedirs(cfg["checkpoints_dir"], exist_ok=True)
    train_log_path = tts.attach_results_file_logger(cfg["run_dir"])
    tts.log.info("Balanced training log file: %s", train_log_path)
    tts.log.info(
        "Balanced train: pure_negative_windows=all kept (no drop) | "
        "positive_window_repeat=%s | train_metrics_every_n_epochs=%s | "
        "early_stopping_patience=%s | selection_metric=%s | min_precision_for_recall=%.3f "
        "(val-only selection)",
        cfg["train_positive_window_repeat"],
        cfg["train_metrics_every_n_epochs"],
        esp,
        cfg["balanced_selection_metric"],
        cfg["balanced_min_precision_for_recall"],
    )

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
                f"{k}={v:.2f}s" for k, v in sorted(totals.items(), key=lambda kv: -kv[1])
            )
            tts.log.info(
                "Excel duration by Tic type (%s rows after Approved filter): %s",
                nrows,
                parts,
            )
        except Exception as e:
            tts.log.warning("Could not summarize Excel Tic type durations: %s", e)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tts.log_concise_run_settings(cfg, device)
    tts.save_training_config_json(cfg)

    from holistic.data.video_timeline_check import run_video_timeline_check_if_configured

    run_video_timeline_check_if_configured(cfg, tts.log)

    full_ds = TicThreeStreamSegmentDataset(mode="train", **tts._dataset_kwargs(cfg))
    n_win = len(full_ds)
    tts.require_windows_for_cv(n_win, str(cfg["segment_root"]), cfg)
    groups = np.array([full_ds.sample_group_id(i) for i in range(n_win)])
    tts.log.info(
        "Dataset: %s sliding windows from %s source groups (balanced: no pure-negative drop).",
        n_win,
        len(np.unique(groups)),
    )

    split_iter, k_folds_effective = tts.build_cv_split_indices(
        groups, n_win, cfg["k_folds"], cfg["seed"]
    )

    fold_metrics: List[BalancedFoldValSummary] = []

    for fold, (train_idx, val_idx) in enumerate(split_iter):
        tts.log.info("Fold %s / %s (balanced train)", fold + 1, k_folds_effective)
        log_val_label_audit(full_ds, val_idx, cfg, fold + 1)
        n_pos_win, n_pure_neg = count_pos_and_pure_negative_windows(full_ds, train_idx)
        p_eff = 1.0
        tts.log.info(
            "Fold %s: train windows pos_win=%s pure_neg_win=%s (all kept, p=1.0)",
            fold + 1,
            n_pos_win,
            n_pure_neg,
        )

        base_rng = np.random.default_rng(
            int(cfg["seed"]) + int(fold) * 1_000_003
        )
        train_work, drop_stats = subsample_train_indices_drop_pure_negative(
            full_ds,
            train_idx,
            base_rng,
            p_eff,
            shuffle_indices=True,
            positive_window_repeat=int(cfg["train_positive_window_repeat"]),
        )
        tts.log.info(
            "Train window subsample: in=%s with_any_pos=%s pos_repeat=%s pos_index_copies=%s "
            "pure_neg=%s pure_neg_kept=%s out=%s",
            drop_stats["n_train_in"],
            drop_stats["n_windows_with_any_positive"],
            drop_stats.get("positive_window_repeat", 1),
            drop_stats.get("n_positive_window_index_copies", drop_stats["n_windows_with_any_positive"]),
            drop_stats["n_pure_negative_windows"],
            drop_stats["n_pure_negative_kept"],
            drop_stats["n_train_out"],
        )

        full_fold_counts = tts.count_per_frame_class_histogram(
            full_ds, train_idx, int(cfg["num_classes"])
        )
        n_pf_full = max(1, sum(full_fold_counts))
        tts.log.info(
            "Full train-fold (no drop) per-frame class_counts=%s pos_frac=%.5f [reference only]",
            full_fold_counts,
            full_fold_counts[1] / n_pf_full if len(full_fold_counts) > 1 else 0.0,
        )

        ce_counts = tts.count_per_frame_class_histogram(
            full_ds, train_work, int(cfg["num_classes"])
        )
        n_pf_ce = max(1, sum(ce_counts))
        tts.log.info(
            "Effective train list per-frame class_counts=%s pos_frac=%.5f [balanced CE weights]",
            ce_counts,
            ce_counts[1] / n_pf_ce if len(ce_counts) > 1 else 0.0,
        )

        criterion = tts.make_cross_entropy_loss(cfg, ce_counts, device)
        model = tts.build_model(cfg, device)
        optimizer, base_lrs = tts.build_optimizer(model, cfg)
        warmup_epochs = max(0, int(cfg.get("warmup_epochs", 0)))
        n_epochs = int(cfg["epochs"])
        scheduler = tts.build_scheduler(optimizer, cfg, n_epochs, warmup_epochs)

        train_loader, val_loader = _build_train_val_loaders_single_dataset(
            cfg, full_ds, train_work, val_idx
        )

        best_sel = float("-inf")
        best_state = None
        val_freq = max(1, int(cfg.get("val_freq", 1)))
        save_freq = max(0, int(cfg.get("save_freq", 0)))
        train_metrics_freq = max(0, int(cfg.get("train_metrics_every_n_epochs", 1)))
        early_patience = max(0, int(cfg.get("early_stopping_patience", 0)))
        es_counter = 0
        min_prec = float(cfg.get("balanced_min_precision_for_recall", 0.5))

        for epoch in range(1, n_epochs + 1):
            tts.apply_warmup_learning_rates(
                optimizer, base_lrs, epoch - 1, warmup_epochs
            )
            tr_loss = tts.train_one_epoch(
                model, train_loader, optimizer, criterion, device, cfg
            )

            train_acc_m: Optional[float] = None
            train_f1_m: Optional[float] = None
            train_vm: Optional[ValFrameMetrics] = None
            if train_metrics_freq > 0 and (
                epoch % train_metrics_freq == 0 or epoch == n_epochs
            ):
                tr_acc, tr_f1, tr_yt, tr_yp = tts.evaluate(
                    model,
                    train_loader,
                    device,
                    cfg,
                    aggregate_overlapping_frames=False,
                )
                train_acc_m, train_f1_m = tr_acc, tr_f1
                train_vm = compute_val_frame_metrics(tr_yt, tr_yp)

            run_val = (epoch % val_freq == 0) or (epoch == n_epochs)
            lr_log = optimizer.param_groups[0]["lr"]
            if run_val:
                y_true, y_pred, y_score = gather_val_labels_preds_and_tic_probs(
                    model, val_loader, device, cfg
                )
                vm = compute_val_frame_metrics(y_true, y_pred)
                pr_a = pr_auc_binary(y_true, y_score)
                r_at = recall_at_min_precision(y_true, y_score, min_prec)
                sel_name, sel_val = selection_scalar(cfg, vm, pr_a, r_at)
                if train_vm is not None:
                    tts.log.info(
                        "Epoch %s | train_loss=%.4f | train n=%s acc=%.4f f1=%.4f p=%.4f r=%.4f "
                        "spec=%.4f | val n=%s acc=%.4f f1=%.4f p=%.4f r=%.4f spec=%.4f | "
                        "val pr_auc=%.4f rec@p>=%.2f=%.4f | sel=%s=%.4f | lr[0]=%.2e",
                        epoch,
                        tr_loss,
                        train_vm.n_samples,
                        train_vm.accuracy,
                        train_vm.f1_tic,
                        train_vm.precision_tic,
                        train_vm.recall_tic,
                        train_vm.specificity,
                        vm.n_samples,
                        vm.accuracy,
                        vm.f1_tic,
                        vm.precision_tic,
                        vm.recall_tic,
                        vm.specificity,
                        pr_a,
                        min_prec,
                        r_at,
                        sel_name,
                        sel_val,
                        lr_log,
                    )
                else:
                    tts.log.info(
                        "Epoch %s | train_loss=%.4f | val n=%s acc=%.4f f1=%.4f p=%.4f r=%.4f "
                        "spec=%.4f | val pr_auc=%.4f rec@p>=%.2f=%.4f | sel=%s=%.4f | lr[0]=%.2e",
                        epoch,
                        tr_loss,
                        vm.n_samples,
                        vm.accuracy,
                        vm.f1_tic,
                        vm.precision_tic,
                        vm.recall_tic,
                        vm.specificity,
                        pr_a,
                        min_prec,
                        r_at,
                        sel_name,
                        sel_val,
                        lr_log,
                    )
                if sel_val >= best_sel:
                    best_sel = sel_val
                    best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                    es_counter = 0
                elif early_patience > 0:
                    es_counter += 1
                    if es_counter >= early_patience:
                        tts.log.info(
                            "Early stopping (balanced fold %s): no improvement in %s for %s "
                            "consecutive validations (patience=%s).",
                            fold + 1,
                            sel_name,
                            early_patience,
                            early_patience,
                        )
                        break
            else:
                if train_acc_m is not None:
                    tts.log.info(
                        "Epoch %s | train_loss=%.4f | train_acc=%.4f train_f1=%.4f | "
                        "val skipped (val_freq=%s) | lr[0]=%.2e",
                        epoch,
                        tr_loss,
                        train_acc_m,
                        train_f1_m,
                        val_freq,
                        lr_log,
                    )
                else:
                    tts.log.info(
                        "Epoch %s | train_loss=%.4f | val skipped (val_freq=%s) | lr[0]=%.2e",
                        epoch,
                        tr_loss,
                        val_freq,
                        lr_log,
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
                tts.log.info("Saved periodic checkpoint %s", periodic_path)

        if best_state is not None:
            model.load_state_dict(best_state)
        y_true, y_pred, y_score = gather_val_labels_preds_and_tic_probs(
            model, val_loader, device, cfg
        )
        fold_vm = compute_val_frame_metrics(y_true, y_pred)
        pr_a = pr_auc_binary(y_true, y_score)
        r_at = recall_at_min_precision(y_true, y_score, min_prec)
        sel_name, sel_val = selection_scalar(cfg, fold_vm, pr_a, r_at)
        fold_metrics.append(
            BalancedFoldValSummary(
                vm=fold_vm,
                pr_auc=pr_a,
                recall_at_min_precision=r_at,
                min_precision=min_prec,
                selection_metric=sel_name,
                selection_value=sel_val,
            )
        )
        rep = classification_report(y_true, y_pred, digits=4)
        tts.log.info(
            "Fold %s/%s FINAL val (best checkpoint reloaded): n=%s acc=%.4f f1=%.4f prec=%.4f "
            "rec=%.4f spec=%.4f | pr_auc=%.4f rec@p>=%.2f=%.4f | selection %s=%.4f",
            fold + 1,
            k_folds_effective,
            fold_vm.n_samples,
            fold_vm.accuracy,
            fold_vm.f1_tic,
            fold_vm.precision_tic,
            fold_vm.recall_tic,
            fold_vm.specificity,
            pr_a,
            min_prec,
            r_at,
            sel_name,
            sel_val,
        )
        tts.log.info("Fold %s/%s classification_report:\n%s", fold + 1, k_folds_effective, rep)
        ckpt_path = os.path.join(
            cfg["checkpoints_dir"], f"best_fold_{fold + 1}.pth"
        )
        torch.save(
            {"model_state_dict": best_state, "config": cfg},
            ckpt_path,
        )
        tts.log.info("Saved %s", ckpt_path)
        print(rep)

    mean_acc = float(np.mean([m.vm.accuracy for m in fold_metrics]))
    mean_f1 = float(np.mean([m.vm.f1_tic for m in fold_metrics]))
    mean_prec = float(np.mean([m.vm.precision_tic for m in fold_metrics]))
    mean_rec = float(np.mean([m.vm.recall_tic for m in fold_metrics]))
    mean_spec = float(np.mean([m.vm.specificity for m in fold_metrics]))
    mean_n = float(np.mean([m.vm.n_samples for m in fold_metrics]))
    mean_pr = float(np.mean([m.pr_auc for m in fold_metrics]))
    mean_r_at = float(np.mean([m.recall_at_min_precision for m in fold_metrics]))
    mean_sel = float(np.mean([m.selection_value for m in fold_metrics]))
    mpv = float(cfg.get("balanced_min_precision_for_recall", 0.5))
    sm = str(cfg.get("balanced_selection_metric", "pr_auc"))
    tts.log.info(
        "Mean val (balanced): n≈%.0f acc=%.4f f1=%.4f prec=%.4f rec=%.4f spec=%.4f | "
        "mean pr_auc=%.4f mean rec@p>=%.2f=%.4f | mean selection %s=%.4f",
        mean_n,
        mean_acc,
        mean_f1,
        mean_prec,
        mean_rec,
        mean_spec,
        mean_pr,
        mpv,
        mean_r_at,
        sm,
        mean_sel,
    )


if __name__ == "__main__":
    main()
