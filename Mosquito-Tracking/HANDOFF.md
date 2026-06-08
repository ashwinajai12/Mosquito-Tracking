# Mosquito Pose-Estimation — Project Handoff

DeepLabCut 3.0 (PyTorch, ResNet-50) markerless pose-estimation project tracking **14 keypoints**
on a mosquito (6 legs × {Base, Knee} + Head + Abdomen_tip) in 192×192 grayscale high-speed
video (999 fps). This is a **trimmed handoff copy** — see "What was included / excluded" below.

---

## 1. Current state

- **Model:** `dlc-models-pytorch/iteration-1/.../train/snapshot-best-890.pt` (the production model).
- **Performance:** test **RMSE 2.66 px**, **mAP 94.72**, mean prediction confidence **0.84** (over 192×192 frames).
- **Hand-labeled training data:** 190 frames across **4 of 20** videos:
  | Video | Frames | Scheme | Completeness |
  |-------|-------:|--------|--------------|
  | 000000 | 20 | 12-kpt (older) | 3 frames incomplete |
  | 000001 | 70 | 14-kpt | complete |
  | 000002 | 50 | 14-kpt | complete |
  | 000003 | 50 | 14-kpt | complete |
- Videos 000004–000019 have **no hand labels** (DLC predictions existed but are excluded from this copy — regenerable via `analyze_videos`).

---

## 2. The key finding (read before doing anything)

A rigorous multi-agent review established that **the dominant accuracy bottleneck is label quality
and training-data coverage — NOT preprocessing or model architecture.** Evidence:

- **Force-labeled occlusions.** Occluded front-leg joints were given guessed coordinates instead of
  being marked absent: **0 of 5,320 label cells are blank (NaN).** Front-leg Base→Knee "limb length"
  collapses to as low as **1.8 px** (mean ~10 px) vs a stable **~31 px ±2** for mid/hind legs —
  physically impossible for a femur, i.e. the knee was placed on top of the base.
- **Outlier-driven error.** Per-keypoint median error is ~1 px, but single-frame max is **48 px** —
  the error budget is a handful of gross wrong frames, not uniform fuzz.
- **A label cross-swap in video 000001:** `Hind_R_Knee ↔ Hind_L_Base` are swapped in frames
  **img00052, img00583, img02893, img13919, img04237** (model confidently disagrees by 42–48 px).
- **Coverage gaps.** Videos **000008** and **000018** have zero training frames and are the weakest
  (confidence 0.781 / 0.793). 000009 and 000012 are second-tier. (000003 is weak *despite* 50
  training frames → label noise, not coverage.)

---

## 3. Recommended next step (highest leverage, cheapest)

Close the **diagnose → fix → MEASURE** loop. The expensive part (finding the exact errors) is done.

1. **Relabel the front-leg frames** flagged in `reports/qc_label_report.csv` (Section A): in the
   napari GUI, **delete (mark absent/NaN)** front-leg knees that are genuinely occluded/tucked;
   **reposition** only the ones where the leg is clearly extended. Spans videos 000000–000003.
2. **Fix the 000001 cross-swap:** in the frames listed above, swap `Hind_R_Knee ↔ Hind_L_Base`
   (verify visually first).
3. **Add coverage:** set `numframes2pick: 25` in `config.yaml`, extract ~25 frames each from
   videos 000008 and 000018 (both included in `videos/`), and label them.
4. **Retrain** (`create_training_dataset` → `train_network`) and **`evaluate_network`**.
5. **Report the front-leg RMSE delta** (before vs after) — that measured improvement is the
   deliverable.

> Validation tip: don't judge on global RMSE (2.66 is already dominated by easy keypoints). Track
> **per-keypoint front-leg test RMSE** and the **count of >10 px outlier frames**.

**Do NOT** invest in GPU/CUDA/Metal preprocessing: 192 px is tiny, preprocessing is not the
bottleneck (inference is), there's no real-time requirement, and it won't improve accuracy. Three
independent reviews converged on this.

---

## 4. Tooling in this workspace (`Mosquito-Ashiwn-2026-03-04/scripts/`)

| Script | What it does | Run |
|--------|--------------|-----|
| `qc_label_check.py` | READ-ONLY. Flags collapsed/outlier keypoint frames + likely mislabels. Output → `reports/qc_label_report.csv`. | `python scripts/qc_label_check.py` |
| `savgol_smooth.py` | Likelihood-weighted Savitzky-Golay smoothing of prediction trajectories → writes `*_smoothed.h5/.csv` (never overwrites). ~50% jitter reduction. NOTE: cosmetic — operates below the 2.66 px noise floor; does not fix the label issues. | `python scripts/savgol_smooth.py <pred.h5>` |
| `extract_coverage_frames.py` | Extracts candidate frames from 000008/000018 for new labeling (kmeans/outlier). | see script header |

`reports/smoothing_before_after.png` shows a raw-vs-smoothed trajectory example.

---

## 5. Environment & commands

```bash
conda activate DEEPLABCUT        # Python 3.10, PyTorch, DLC 3.0.0rc13 (pandas 2.3.3)
```
```python
import deeplabcut
config = ".../Mosquito-Handoff/Mosquito-Ashiwn-2026-03-04/config.yaml"
deeplabcut.create_training_dataset(config)
deeplabcut.train_network(config)
deeplabcut.evaluate_network(config)
deeplabcut.analyze_videos(config, [video_path])
```

**Labeling a specific video** (do NOT use `label_frames`, it opens the wrong folder):
```python
import napari
viewer = napari.Viewer()
viewer.open(".../labeled-data/Mosquito-Cam_m2_id12_000008", plugin="napari-deeplabcut")
napari.run()
```

See `CLAUDE.md` for full bodypart scheme, anatomy notes, and annotation format.

---

## 6. What was included / excluded in this trimmed copy

**Included:** `config.yaml`; the 4 labeled-data folders (ground truth + frames); `training-datasets/iteration-1`;
the trained model (`iteration-1/shuffle1/snapshot-best-890.pt` only); QC/smoothing scripts; the QC report;
videos 000008 & 000018 (needed for the next labeling step); **`analyzed-videos/` — all 20 DLC labeled
overlay videos (`*_p60_labeled.mp4`) + all 24 best-890 prediction CSVs** (incl. the 000000 cropped/
shifted/smoothed variants); `CLAUDE.md`; this `HANDOFF.md`.

> `analyzed-videos/` holds the model's auto-labeled predictions (`x, y, likelihood` per keypoint per
> frame) for all 20 videos plus the rendered overlay videos. The matching `.h5`/`.pickle` files were
> NOT copied (the CSVs carry the same coordinates; `.h5` is regenerable via `analyze_videos`).

**Excluded (regenerable or not needed):** the other 18 raw videos; the `.h5`/`.pickle` analysis files
and the older best-10 prediction generation; the `OneDrive_1_3-31-2026` output dump;
`dlc-models-pytorch/iteration-0`; untrained shuffles 2–6; intermediate epoch snapshots (900–1000);
the `mosquito-cuda/` and `roi_crop/` subprojects.

**Config note:** `project_path` in `config.yaml` has been updated to this workspace. The `video_sets`
paths still reference the original `/Users/ashwinajai/Documents/...` location and may need updating if
you re-run `analyze_videos` on the full set — the labeled-data and training pipeline do not depend on them.
