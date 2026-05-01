"""
Train-only sliding-window index sampling (no new tensor I/O).

Keeps every window that contains **at least one positive (tic) frame**; windows that are
**pure negative** (all frames non-tic) are passed through with Bernoulli probability ``p``.
``train_three_stream_balanced`` always uses ``p=1`` (no drop). Other callers may pass any ``p``.

Optional **positive window oversampling:** with ``positive_window_repeat=R`` (``R>1``), each
index whose window has ≥1 tic frame is listed **R** times in the returned train index array
(``np.repeat`` on those indices). Pure-negative windows still appear at most once. This only
changes which windows the ``DataLoader`` draws each epoch; no extra framework is required.

Used by ``holistic.training.train_three_stream_balanced``; validation should use the full
fold ``val_idx`` unchanged.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from holistic.data.dataset import TicThreeStreamSegmentDataset


def count_pos_and_pure_negative_windows(
    dataset: TicThreeStreamSegmentDataset,
    train_idx: np.ndarray,
) -> Tuple[int, int]:
    """
    Count train-fold sliding windows: ``n_pos_win`` has ≥1 tic frame; ``n_pure_neg`` is all non-tic.
    """
    train_idx = np.asarray(train_idx, dtype=np.int64).ravel()
    n_pos_win = 0
    n_pure_neg = 0
    for i in train_idx:
        if window_has_positive_frame(dataset, int(i)):
            n_pos_win += 1
        else:
            n_pure_neg += 1
    return n_pos_win, n_pure_neg


def auto_pure_negative_keep_prob(n_pos_win: int, n_pure_neg: int) -> float:
    """
    Bernoulli keep probability for **pure-negative** windows so that, in expectation, the number
    of kept pure-negative windows matches ``n_pos_win`` (window-level balance with the set of
    windows that touch at least one tic frame).

    * ``p = min(1, n_pos_win / n_pure_neg)`` when ``n_pure_neg > 0`` and ``n_pos_win > 0``.
    * If there are no pure-negative windows, returns ``1.0``.
    * If there are no positive-touching windows but pure negatives exist, returns ``1.0`` (keep all)
      so the train loader is not empty.
    """
    if n_pure_neg <= 0:
        return 1.0
    if n_pos_win <= 0:
        return 1.0
    return float(min(1.0, n_pos_win / float(n_pure_neg)))


def window_has_positive_frame(dataset: TicThreeStreamSegmentDataset, idx: int) -> bool:
    """True if any frame in window ``idx`` is positive class (label > 0 for binary)."""
    lab = dataset.frame_labels_for_index(int(idx))
    return bool((lab > 0).any().item())


def subsample_train_indices_drop_pure_negative(
    dataset: TicThreeStreamSegmentDataset,
    train_idx: np.ndarray,
    rng: np.random.Generator,
    pure_negative_keep_prob: float,
    shuffle_indices: bool = True,
    positive_window_repeat: int = 1,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Args:
        dataset: Same dataset used for training (for label lookup only on indices).
        train_idx: Global window indices in the train fold (e.g. from GroupKFold).
        rng: NumPy random generator (use fold-dependent seed for reproducibility).
        pure_negative_keep_prob: For windows with **no** positive frame, keep with this probability.
        shuffle_indices: If True, shuffle the returned index array (train order).
        positive_window_repeat: Integer ``>= 1``. Each window index that has ≥1 positive frame
            appears this many times in the output list (oversampling). Pure-negative indices
            appear at most once.

    Returns:
        (filtered_train_idx, stats dict with counts for logging).

    Raises:
        ValueError: if ``pure_negative_keep_prob`` not in ``[0, 1]``, or ``positive_window_repeat < 1``.
    """
    p = float(pure_negative_keep_prob)
    if p < 0.0 or p > 1.0:
        raise ValueError(f"pure_negative_keep_prob must be in [0, 1], got {p}")
    r = int(positive_window_repeat)
    if r < 1:
        raise ValueError(f"positive_window_repeat must be >= 1, got {positive_window_repeat}")

    train_idx = np.asarray(train_idx, dtype=np.int64).ravel()
    with_pos: List[int] = []
    pure_neg: List[int] = []
    for i in train_idx:
        ii = int(i)
        if window_has_positive_frame(dataset, ii):
            with_pos.append(ii)
        else:
            pure_neg.append(ii)

    n_pos_win = len(with_pos)
    n_pure_neg = len(pure_neg)
    with_pos_arr = np.asarray(with_pos, dtype=np.int64)
    pos_part = np.repeat(with_pos_arr, r) if r > 1 else with_pos_arr

    if n_pure_neg == 0:
        out = pos_part.copy()
        if shuffle_indices:
            rng.shuffle(out)
        stats: Dict[str, Any] = {
            "n_train_in": int(len(train_idx)),
            "n_windows_with_any_positive": n_pos_win,
            "n_pure_negative_windows": n_pure_neg,
            "n_pure_negative_kept": n_pure_neg,
            "positive_window_repeat": r,
            "n_positive_window_index_copies": int(pos_part.size),
            "n_train_out": int(len(out)),
        }
        return out, stats

    mask = rng.random(n_pure_neg) < p
    kept_neg = np.asarray(pure_neg, dtype=np.int64)[mask]
    out = np.concatenate([pos_part, kept_neg])
    if shuffle_indices:
        rng.shuffle(out)
    stats = {
        "n_train_in": int(len(train_idx)),
        "n_windows_with_any_positive": n_pos_win,
        "n_pure_negative_windows": n_pure_neg,
        "n_pure_negative_kept": int(kept_neg.size),
        "positive_window_repeat": r,
        "n_positive_window_index_copies": int(pos_part.size),
        "n_train_out": int(out.size),
    }
    return out, stats
