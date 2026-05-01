# Holistic Training Quick Guide

This README explains the two most common workflows in this folder:

1. Run balanced K-fold training (`train_three_stream_balanced.py`)
2. Run post-training evaluation plotting (`eval_plot.py`)

All commands below are intended to be run from the repository root (`tic_holistic`).

## Preprocessing (MediaPipe Holistic export)

Before training, generate session folders (landmarks JSON and optional face crops) with:
`holistic/holistic_landmarks/tic_video_processor.py`.

### Batch mode (recommended)

```bash
python -m holistic.holistic_landmarks.tic_video_processor \
  --data_root DATA/raw_videos \
  --output_root DATA/output_all \
  --frame_interval 1 \
  --save_cropped_faces
```

This creates:

```text
DATA/output_all/<participant>/<video_session>/
  cropped_faces/face_000000.jpg ...
  <participant>_<video_session>_landmarks.json
```

### Single-video mode

```bash
python -m holistic.holistic_landmarks.tic_video_processor \
  DATA/raw_videos/<participant>/<video>.mp4 \
  --output_root DATA/output_all \
  --frame_interval 1 \
  --save_cropped_faces
```

### Common preprocessing options

- `--frame_interval`: process every N-th frame (`1` = every frame).
- `--save_cropped_faces`: needed if you will use the `vit` stream.
- `--face_crop_size`: crop size for `cropped_faces` (default 224).
- `--participant_id`, `--video_id`: batch filtering controls.
- `--save_frames`: additionally saves raw/annotated frame images (debug use).

Notes:

- The script writes `frame_index` in each JSON item; training uses this as the timeline key.
- If `face_landmarker.task` is available next to the processor script, optional face blendshapes
  are exported into the same JSON entries.

## Data structure

The training code expects a holistic export tree under `segment_root`:

```text
DATA/output_all/
  <participant_id>/
    <video_session_folder>/
      cropped_faces/
        face_000000.jpg
        face_000001.jpg
        ...
      <something>_landmarks.json
      face_landmarks_blendshapes.json   # optional (or other blendshape files/folders)
```

Each `<video_session_folder>` normally contains `cropped_faces` plus one or more JSON artifacts
exported from the holistic pipeline. The key file is `*_landmarks.json` (stored directly under
`<video_session_folder>`, at the same level as `cropped_faces`). It is a frame list (JSON array),
and the dataset uses `frame_index` as the timeline key. Typical per-frame content includes pose
landmarks (`pose_landmarks`) and face-related landmark/blendshape information.

If JSON frame indices are present, sliding windows follow the dense JSON timeline. The
`cropped_faces` folder can be sparse (for example, frames without a detected face). In that case,
missing RGB crops are replaced with a black placeholder image and marked via `face_crop_valid=0`.
If no usable JSON timeline is found, windowing falls back to the sorted crop file list.

With Excel annotations (`--annotation-path`), labels are generated per frame from tic time
intervals. Without Excel annotations, legacy `tic/non-tic` folder labeling is used.

The four model streams read data as follows:

- `vit`: RGB face crops from
  `.../<video_session_folder>/cropped_faces/face_<frame_index>.jpg`.
- `blend`: blendshape vectors aligned to window frame indices (for example from
  `face_landmarks_blendshapes.json` or equivalent blendshape sources).
- `landmark`: face landmark motion tensor (typically 468 points, channels configured as 3 or 7)
  built from session landmark data and aligned to each window.
- `body`: body pose motion tensor (`[C, T, 33]`, with `C` as 3 or 7) from `pose_landmarks` in
  `*_landmarks.json`.

## 1) Balanced training

### What it does

`holistic/training/train_three_stream_balanced.py` runs K-fold training with:

- no dropping of pure-negative windows
- optional positive-window repetition (`--train-positive-window-repeat`)
- validation metrics suitable for tic detection (F1 / precision / recall / specificity / PR-AUC)
- best checkpoint selection by a chosen validation metric (`--balanced-selection-metric`)

### Minimal command

```bash
python -m holistic.training.train_three_stream_balanced \
  --experiment-name BLB_16 \
  --data-root DATA/output_all \
  --annotation-path DATA/annotation/tic_annotation_english.xlsx
```

### Stream selection and kinematic chains

You can choose active streams with `--streams` (comma-separated). Valid stream names are:
`vit`, `blend`, `landmark`, `body`.

Important constraints:

- `body` is required.
- At least one face stream is required (`vit`, `blend`, or `landmark`).

Example:

```bash
python -m holistic.training.train_three_stream_balanced \
  --experiment-name BLB_16 \
  --data-root DATA/output_all \
  --annotation-path DATA/annotation/tic_annotation_english.xlsx \
  --streams blend,landmark,body
```

Kinematic chains are configured in `training_config.json` (saved in the run folder), using:

- `face_kinematic_chains`
- `body_kinematic_chains`

They define landmark grouping/order used by the face/body motion patch encoders. In practice, keep
the default chains unless you have a strong reason to re-define the anatomical grouping.

### Important parameters and practical meaning

- `--window-len`: number of frames per sample window. Larger values add more temporal context but
  increase memory and can reduce the number of valid windows.
- `--window-stride`: shift between consecutive window starts. Smaller stride creates more overlap
  and more training samples.
- `--frame-sample-interval`: temporal downsampling before windowing (`1` = use all frames).
- `--source-video-fps`: used to map `frame_index -> seconds` for Excel tic interval labeling.
- `--k-folds`: number of CV folds; splitting is group-aware at source-video/session level.
- `--epochs`: max training epochs per fold.
- `--batch-size`: samples per iteration; increase for throughput if GPU memory allows.
- `--lr`: main learning rate for head/non-LoRA groups.
- `--motion-lr`: learning rate for LoRA-style motion groups (if enabled in config).
- `--warmup-epochs`: linear warmup length for early optimization stabilization.
- `--val-freq`: validation interval (epochs). `1` gives full monitoring at every epoch.
- `--save-freq`: periodic checkpoint interval (`0` disables periodic saves).
- `--train-positive-window-repeat`: oversamples windows containing tic frames; useful when positives
  are sparse.
- `--balanced-selection-metric`: metric used for best-checkpoint selection and early stopping
  (`f1`, `pr_auc`, `recall_at_precision`).
- `--balanced-min-precision-for-recall`: precision floor used when
  `balanced-selection-metric=recall_at_precision`.
- `--early-stopping-patience`: stop fold training after this many validations without improvement.

For setups similar to BLB_16, a common starting point is:

- `--window-len 24(or32) --window-stride 8 --frame-sample-interval 1`
- `--k-folds 4 --epochs 150 --batch-size 32`
- `--val-freq 1 --save-freq 10`
- `--train-positive-window-repeat 2`
- `--balanced-selection-metric f1 --early-stopping-patience 15`

### Outputs

A run is created under:

- `results/<experiment-name>/`

Key files/directories:

- `training_config.json` (full resolved config used by the run)
- `train.log`
- `checkpoints/`
  - `best_fold_1.pth`, ..., `best_fold_K.pth`
  - optional periodic checkpoints such as `fold_1_epoch_10.pth` (controlled by `--save-freq`)

---

## 2) Evaluation plotting (all folds)

### What it does

`holistic/training/eval_plot.py`:

- loads `training_config.json`
- rebuilds the same K-fold validation splits
- loads checkpoints fold-by-fold
- runs validation inference
- writes:
  - one combined confusion-matrix figure (subplots by fold)
  - one combined ROC figure (all folds overlaid)

### Minimal command

```bash
python -m holistic.training.eval_plot \
  --config results/BLB_16/training_config.json
```

### Checkpoint control

Use `--checkpoint` as either:

- **a directory** (recommended):
  - auto-selects `best_fold_k.pth`, or falls back to latest `fold_k_epoch_*.pth`
- **a single `.pth` file**:
  - uses that checkpoint for all folds

Use `--epoch N` when you want a fixed periodic checkpoint epoch across folds:

- with checkpoint directory mode, it loads `fold_<k>_epoch_<N>.pth` for each fold
- this is useful for comparing the same training stage across all folds
- if `--checkpoint` is a single `.pth` file, `--epoch` is ignored

Examples:

```bash
python -m holistic.training.eval_plot \
  --config results/BLB_16/training_config.json \
  --checkpoint results/BLB_16/checkpoints
```

```bash
python -m holistic.training.eval_plot \
  --config results/BLB_16/training_config.json \
  --checkpoint results/BLB_16/checkpoints \
  --epoch 80
```

```bash
python -m holistic.training.eval_plot \
  --config results/BLB_16/training_config.json \
  --checkpoint results/BLB_16/checkpoints/fold_1_epoch_80.pth
```

### Output figures

By default figures are saved to:

- `results/<experiment-name>/plots/`

Typical outputs:

- `val_confusion_matrix_all_folds_frame.png`
- `val_roc_curve_all_folds_frame.png`
- `val_confusion_matrix_all_folds_window.png`
- `val_roc_curve_all_folds_window.png`

(`--eval-modes` controls whether `frame`, `window`, `config`, or `both` are generated.)

---

## Notes

- Utilize MotionPaches model from `https://github.com/line/MotionPatches.git`
- Use the same Python environment for training and plotting.
- If paths in `training_config.json` are relative, run commands from repo root.
- If your data layout changes, verify `segment_root`, `annotation_path`, and windowing parameters in `training_config.json`.
