# `holistic.data` layout

## Top-level modules (main entry points)

| Module | Role |
|--------|------|
| **`dataset.py`** | Defines `TicThreeStreamSegmentDataset`: sliding windows over cropped faces, blendshapes, face mesh motion, labels, and body pose tensors `[C, T, 33]` (loaded from holistic JSON when `use_body_pose=True`, else zeros). The default training script keeps `use_body_pose=True` and requires the **body** model stream. |
| **`body_dataset.py`** | Body-side **helpers only** (not a `Dataset` subclass): find holistic `*_landmarks.json`, load pose time series, align frames to a window, build `[C, T, 33]` tensors (3- or 7-channel). Called from `dataset` when `use_body_pose` is on. |

## `utils/` — shared building blocks

Small, importable pieces so `dataset.py` stays readable. Nothing here is a dataset class.

| Module | Role |
|--------|------|
| **`tic_annotation.py`** | Read tic time intervals from Excel; merge intervals; map a video folder name to annotation IDs; test whether a timestamp falls inside a tic. |
| **`sliding_windows.py`** | Scan holistic or legacy folder trees and emit sliding-window sample dicts (frame paths, indices, group ids for cross-validation). |
| **`blend_io.py`** | Load blendshape vectors per window: from `face_landmarks_blendshapes.json`, segment-level `.npy`, or per-frame files under `blendshapes` / `landmarks`. |
| **`face_mesh_io.py`** | Load face landmarks from JSON or NPY, align to window indices, output `[3 or 7, T, K]` motion tensors (7ch adds visibility + acceleration layout via `landmark_kinematics`). |
| **`landmark_kinematics.py`** | Pure numpy: per-joint acceleration, assembling the 7-channel motion layout `[x,y,z, vis, ax,ay,az]` used by both face and body streams. |

Import the public API from `holistic.data` (re-exports) or from these submodules directly when needed.
