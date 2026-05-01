"""Excel tic-interval loading and time alignment (annotation mode)."""
from __future__ import annotations

import re
from datetime import datetime, time, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Default positive class for ``positive_tic_types`` when restricting by Excel ``Tic type`` column.
# ``Complex Tic`` is reserved for future sheets (no audio / vocal tics in this experiment).
DEFAULT_POSITIVE_TIC_TYPES: Tuple[str, ...] = ("Motor Tic", "Complex Tic")


def merge_intervals(intervals: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda x: x[0])
    out = [intervals[0]]
    for a, b in intervals[1:]:
        la, lb = out[-1]
        if a <= lb:
            out[-1] = (la, max(lb, b))
        else:
            out.append((a, b))
    return out


def cell_to_seconds(cell) -> float:
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return 0.0
    if isinstance(cell, timedelta):
        return float(cell.total_seconds())
    if isinstance(cell, time):
        return (
            cell.hour * 3600.0
            + cell.minute * 60.0
            + cell.second
            + cell.microsecond / 1e6
        )
    if isinstance(cell, datetime):
        return (
            cell.hour * 3600.0
            + cell.minute * 60.0
            + cell.second
            + cell.microsecond / 1e6
        )
    s = str(cell).strip()
    parts = s.split(":")
    if len(parts) == 3:
        h, m, sec = parts
        return int(h) * 3600 + int(m) * 60 + float(sec)
    if len(parts) == 2:
        m, sec = parts
        return int(m) * 60 + float(sec)
    return float(s)


def normalize_video_id(s: str) -> str:
    return re.sub(r"\s+", "", s.upper().replace("_", "-"))


def _row_passes_approved(row, col_appr: str, df, use_approved_only: bool) -> bool:
    if not use_approved_only or col_appr not in df.columns:
        return True
    appr = row[col_appr]
    if isinstance(appr, (bool, np.bool_)) and not bool(appr):
        return False
    if appr is not None and not bool(appr) and str(appr).lower() not in (
        "true",
        "1",
        "yes",
    ):
        return False
    return True


def load_tic_intervals_from_excel(
    path: str,
    use_approved_only: bool,
    pd,
    *,
    positive_tic_types: Optional[Sequence[str]] = None,
) -> Dict[str, List[Tuple[float, float]]]:
    """
    Load merged tic intervals per ``Video ID``.

    If ``positive_tic_types`` is set (e.g. ``("Motor Tic", "Complex Tic")``), only Excel rows whose
    ``Tic type`` cell is in that sequence become tic time (e.g. exclude ``Vocal Tic`` when not listed).
    If ``None``, every row with valid timestamps is used (legacy behaviour).
    """
    df = pd.read_excel(path)
    col_vid = "Video ID"
    col_start = "Timestamp (start)"
    col_end = "Timestamp (end)"
    col_appr = "Approved"
    col_tic_type = "Tic type"
    for c in (col_vid, col_start, col_end):
        if c not in df.columns:
            raise ValueError(f"Annotation file missing column {c!r}; got {list(df.columns)}")

    allowed: Optional[Tuple[str, ...]] = None
    if positive_tic_types is not None:
        allowed = tuple(str(x).strip() for x in positive_tic_types if str(x).strip())
        if not allowed:
            allowed = None
        elif col_tic_type not in df.columns:
            raise ValueError(
                f"Annotation file missing {col_tic_type!r} (required when "
                f"positive_tic_types is set); got {list(df.columns)}"
            )

    merged: Dict[str, List[Tuple[float, float]]] = {}
    for _, row in df.iterrows():
        if not _row_passes_approved(row, col_appr, df, use_approved_only):
            continue
        if allowed is not None:
            raw_tt = row[col_tic_type] if col_tic_type in row.index else None
            tt = str(raw_tt).strip() if raw_tt is not None and not (
                isinstance(raw_tt, float) and np.isnan(raw_tt)
            ) else ""
            if tt.lower() == "nan" or tt not in allowed:
                continue
        vid = str(row[col_vid]).strip()
        if not vid or vid.lower() == "nan":
            continue
        t0 = cell_to_seconds(row[col_start])
        t1 = cell_to_seconds(row[col_end])
        if t1 < t0:
            t0, t1 = t1, t0
        merged.setdefault(vid, []).append((float(t0), float(t1)))

    for vid in list(merged.keys()):
        merged[vid] = merge_intervals(merged[vid])
    return merged


def excel_interval_duration_by_tic_type(
    path: str,
    use_approved_only: bool,
    pd,
) -> Tuple[Dict[str, float], int]:
    """
    Per ``Tic type`` value: total annotated duration in seconds (sum of end-start per row).

    Returns ``(seconds_per_type, n_rows_used)`` after the same ``Approved`` filter as loading.
    Rows with missing ``Tic type`` are counted under ``'<missing>'``.
    """
    df = pd.read_excel(path)
    col_vid = "Video ID"
    col_start = "Timestamp (start)"
    col_end = "Timestamp (end)"
    col_appr = "Approved"
    col_tt = "Tic type"
    for c in (col_vid, col_start, col_end):
        if c not in df.columns:
            raise ValueError(f"Annotation file missing column {c!r}; got {list(df.columns)}")

    totals: Dict[str, float] = {}
    n_used = 0
    for _, row in df.iterrows():
        if not _row_passes_approved(row, col_appr, df, use_approved_only):
            continue
        vid = str(row[col_vid]).strip()
        if not vid or vid.lower() == "nan":
            continue
        t0 = cell_to_seconds(row[col_start])
        t1 = cell_to_seconds(row[col_end])
        if t1 < t0:
            t0, t1 = t1, t0
        dur = max(0.0, float(t1 - t0))
        if col_tt in df.columns:
            raw = row[col_tt]
            if raw is not None and not (isinstance(raw, float) and np.isnan(raw)):
                lab = str(raw).strip()
                if lab.lower() == "nan":
                    lab = "<missing>"
            else:
                lab = "<missing>"
        else:
            lab = "<missing>"
        totals[lab] = totals.get(lab, 0.0) + dur
        n_used += 1
    return totals, n_used


def resolve_annotation_video_id(
    tic_intervals: Dict[str, List[Tuple[float, float]]],
    video_folder_name: str,
) -> Optional[str]:
    if not tic_intervals:
        return None
    fn = normalize_video_id(video_folder_name)
    best_key = None
    best_len = -1
    for key in tic_intervals:
        kn = normalize_video_id(key)
        if fn.startswith(kn) or kn in fn:
            if len(kn) > best_len:
                best_len = len(kn)
                best_key = key
    return best_key


def seconds_inside_tic(
    tic_intervals: Dict[str, List[Tuple[float, float]]],
    video_folder_name: str,
    t_sec: float,
) -> bool:
    key = resolve_annotation_video_id(tic_intervals, video_folder_name)
    if key is None:
        return False
    for a, b in tic_intervals.get(key, []):
        if a <= t_sec <= b:
            return True
    return False
