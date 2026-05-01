"""
Optional check: holistic JSON ``frame_index`` timeline vs raw video duration (OpenCV).

Training assumes ``t_sec = frame_index / source_video_fps`` for Excel labels. If the last
exported frame index and ``source_video_fps`` do not match the real media length, labels and
windows can be systematically shifted.

Comparison: ``(max_frame_index + 1) / source_video_fps`` vs ``cv2`` duration
``CAP_PROP_FRAME_COUNT / CAP_PROP_FPS``. A small fixed tolerance avoids false positives from
container metadata rounding.
"""
from __future__ import annotations

import logging
import os
from typing import List, Optional

from holistic.data.utils.sliding_windows import discover_holistic_json_timeline

_VIDEO_EXTS = (".mp4", ".MP4", ".mov", ".MOV", ".avi", ".AVI", ".mkv", ".MKV")

# Not configurable via CLI: only suppresses spurious failures from inaccurate container metadata.
_DURATION_MATCH_TOLERANCE_SEC = 0.5


def _duration_seconds_cv2(video_path: str) -> float:
    try:
        import cv2
    except ImportError as e:
        raise RuntimeError(
            "OpenCV is required for --video-root checks. Install e.g. "
            "`pip install opencv-python-headless`."
        ) from e
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cv2.VideoCapture could not open {video_path!r}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        n = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 1e-6 or n <= 0:
            raise RuntimeError(
                f"Invalid cv2 metadata for {video_path!r}: fps={fps} frame_count={n}"
            )
        return n / fps
    finally:
        cap.release()


def resolve_raw_video_path(video_root: str, participant: str, video_stem: str) -> Optional[str]:
    """
    Map ``segment_root/<participant>/<video_stem>/`` to a file under
    ``video_root/<participant>/<video_stem>.<ext>`` (same layout as ``tic_video_processor`` batch).
    """
    pdir = os.path.join(video_root, participant)
    if not os.path.isdir(pdir):
        return None
    for ext in _VIDEO_EXTS:
        p = os.path.join(pdir, video_stem + ext)
        if os.path.isfile(p):
            return p
    for fn in sorted(os.listdir(pdir)):
        stem, ext = os.path.splitext(fn)
        ext_l = ext.lower()
        if ext_l not in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
            continue
        if stem.lower() == video_stem.lower():
            return os.path.join(pdir, fn)
    return None


def _mismatch_report_block(
    participant: str,
    video_stem: str,
    video_path: str,
    max_frame_index: int,
    source_video_fps: float,
    computed_seconds: float,
    video_duration_seconds: float,
) -> str:
    return (
        f"session: {participant}/{video_stem}\n"
        f"  video_file: {video_path}\n"
        f"  max_frame_index (JSON, last frame index): {max_frame_index}\n"
        f"  source_video_fps: {source_video_fps}\n"
        f"  computed_seconds = (max_frame_index + 1) / fps: {computed_seconds:.6f}\n"
        f"  video_duration_seconds (cv2): {video_duration_seconds:.6f}\n"
    )


def assert_holistic_json_timeline_matches_videos(
    segment_root: str,
    video_root: str,
    source_video_fps: float,
    *,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    Walk ``segment_root`` like holistic training data; for each session folder with JSON
    frame indices, compare ``(max_frame_index + 1) / source_video_fps`` to cv2 video duration.

    Raises ``AssertionError`` with per-video fields on mismatch.
    """
    log = logger or logging.getLogger(__name__)
    segment_root = os.path.abspath(segment_root)
    video_root = os.path.abspath(video_root)
    if not os.path.isdir(segment_root):
        raise FileNotFoundError(f"segment_root not found: {segment_root!r}")
    if not os.path.isdir(video_root):
        raise FileNotFoundError(f"video_root not found: {video_root!r}")
    if source_video_fps <= 0:
        raise ValueError("source_video_fps must be positive")

    failures: List[str] = []
    skipped_no_json = 0
    checked = 0

    for participant in sorted(os.listdir(segment_root)):
        pdir = os.path.join(segment_root, participant)
        if not os.path.isdir(pdir):
            continue
        for vf in sorted(os.listdir(pdir)):
            vpath = os.path.join(pdir, vf)
            if not os.path.isdir(vpath):
                continue
            fis = discover_holistic_json_timeline(vpath)
            if not fis:
                skipped_no_json += 1
                continue
            max_fi = max(fis)
            vid_path = resolve_raw_video_path(video_root, participant, vf)
            if vid_path is None:
                failures.append(
                    f"session: {participant}/{vf}\n"
                    f"  video_file: (not found under {os.path.join(video_root, participant)!r} "
                    f"for stem {vf!r})\n"
                    f"  max_frame_index (JSON, last frame index): {max_fi}\n"
                    f"  source_video_fps: {source_video_fps}\n"
                    f"  computed_seconds = (max_frame_index + 1) / fps: "
                    f"{float(max_fi + 1) / float(source_video_fps):.6f}\n"
                    f"  video_duration_seconds (cv2): (no video file)\n"
                )
                continue
            try:
                duration = _duration_seconds_cv2(vid_path)
            except Exception as e:
                failures.append(
                    f"session: {participant}/{vf}\n"
                    f"  video_file: {vid_path}\n"
                    f"  max_frame_index (JSON, last frame index): {max_fi}\n"
                    f"  source_video_fps: {source_video_fps}\n"
                    f"  computed_seconds = (max_frame_index + 1) / fps: "
                    f"{float(max_fi + 1) / float(source_video_fps):.6f}\n"
                    f"  video_duration_seconds (cv2): (cv2 error: {e})\n"
                )
                continue

            t_end_json = float(max_fi + 1) / float(source_video_fps)
            delta = abs(t_end_json - duration)
            checked += 1
            if delta > _DURATION_MATCH_TOLERANCE_SEC:
                failures.append(
                    _mismatch_report_block(
                        participant,
                        vf,
                        vid_path,
                        max_fi,
                        source_video_fps,
                        t_end_json,
                        duration,
                    )
                )

    log.info(
        "Video↔JSON timeline check: checked_sessions=%s skipped_no_json=%s "
        "segment_root=%s video_root=%s source_video_fps=%s",
        checked,
        skipped_no_json,
        segment_root,
        video_root,
        source_video_fps,
    )
    if not failures:
        log.info("Video↔JSON timeline check: all %s sessions within tolerance.", checked)
        return
    msg = "Video timeline does not match JSON vs source video:\n\n" + "\n".join(failures)
    raise AssertionError(msg)


def run_video_timeline_check_if_configured(
    cfg: dict, logger: Optional[logging.Logger] = None
) -> None:
    """No-op unless ``annotation_path`` and ``video_root`` are both set in ``cfg``."""
    log = logger or logging.getLogger(__name__)
    if not cfg.get("annotation_path") or not cfg.get("video_root"):
        return
    assert_holistic_json_timeline_matches_videos(
        str(cfg["segment_root"]),
        str(cfg["video_root"]),
        float(cfg.get("source_video_fps", 30.0)),
        logger=log,
    )
