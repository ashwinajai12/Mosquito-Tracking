# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

DeepLabCut (DLC) pose estimation project for tracking mosquito leg joints. Single-animal, single-camera setup tracking 12 keypoints (6 legs × Base + Knee) on 192×192px grayscale video at 999 fps.

- **DLC version:** 3.0.0rc13 (pre-release, PyTorch engine)
- **Conda env:** DEEPLABCUT (`conda activate DEEPLABCUT`, Python 3.10)
- **Config:** `Mosquito-Ashiwn-2026-03-04/config.yaml`
- **Video:** `Mosquito-Cam_m2_id12_000000.mp4` (192×192, 20,001 frames, ~20 sec)

## Bodypart Scheme

12 markers in 6 pairs (Base = thorax attachment, Knee = femur-tibia joint):
```
Front_R_Base/Knee, Front_L_Base/Knee
Mid_R_Base/Knee,   Mid_L_Base/Knee
Hind_R_Base/Knee,  Hind_L_Base/Knee
```
Skeleton connects each Base→Knee pair. Scorer name: `Ashiwn`.

## Environment Setup

```bash
conda env create -f DEEPLABCUT.yaml
conda activate DEEPLABCUT
```

## DLC Workflow Commands

All commands use the config path variable:
```python
import deeplabcut
config = "/Users/ashwinajai/Documents/Mosquito Behavior/Mosquito-Ashiwn-2026-03-04/config.yaml"
```

| Stage | Command |
|-------|---------|
| Extract frames | `deeplabcut.extract_frames(config, mode="automatic", algo="kmeans", userfeedback=False)` |
| Label frames (GUI) | See note below on opening specific video folder |
| Check labels | `deeplabcut.check_labels(config)` |
| Create training set | `deeplabcut.create_training_dataset(config)` |
| Train | `deeplabcut.train_network(config)` |
| Evaluate | `deeplabcut.evaluate_network(config)` |
| Analyze video | `deeplabcut.analyze_videos(config, [video_path])` |

## Opening the Label GUI for a Specific Video

**IMPORTANT:** `deeplabcut.label_frames(config)` defaults to the first video folder. To open a specific video's frames, use napari directly:

```python
import napari
folder = "/Users/ashwinajai/Documents/Mosquito Behavior/Mosquito-Ashiwn-2026-03-04/labeled-data/Mosquito-Cam_m2_id12_000001"
viewer = napari.Viewer()
viewer.open(folder, plugin="napari-deeplabcut")
napari.run()
```

Replace the folder path with the specific `labeled-data/<video_name>/` directory you want to label. Never use `deeplabcut.label_frames(config)` when you need a specific video — it will open the wrong one.

## Key Paths

- **Project root:** `Mosquito-Ashiwn-2026-03-04/`
- **Labeled data:** `Mosquito-Ashiwn-2026-03-04/labeled-data/Mosquito-Cam_m2_id12_000000/`
- **Annotations:** `CollectedData_Ashiwn.csv` and `.h5` (HDF5 key: `df_with_missing`)
- **Check labels output:** `Mosquito-Cam_m2_id12_000000_labeled/`

## Annotation Format

Pandas DataFrame with 3-level MultiIndex columns: `(scorer, bodypart, coord)` where coord is `x` or `y`. Index is relative image path like `labeled-data/Mosquito-Cam_m2_id12_000000/img01886.png`. Saved as both CSV and HDF5.

## Auto-Labeling Script

**Current:** `/tmp/label_v10.py` — automated keypoint estimation using image processing. Uses PCA body axis, cross-sectional width for thorax detection, angular sector search with absolute pixel distances. Includes 5 manual overrides for frame-specific corrections. Produces labels saved to `CollectedData_Ashiwn.csv/.h5`.

### Critical Lessons Learned (v6→v10 iterations)

1. **Use absolute pixel distances, NOT body_L fractions.** `body_L` (3rd-97th percentile of body projection) is ~184px because it includes antennae + proboscis. This is 2x the actual body. All distance-based search ranges become too large when expressed as body_L fractions. v10 switched to absolute pixel ranges (e.g., base: 8-28px, knee: 18-60px from thorax) which are stable across frames.

2. **Antenna exclusion needs absolute headward cutoff.** Antennae start at ~dot_head=10 headward of thorax; front legs emerge at dot_head≈0. A relative cutoff like `0.18 * body_L = 33px` is far too loose. Use `dot_head < 6` (absolute 6px). Additionally, any thin structure (dt < 3.0) headward of thorax (dot_head > 3) is antenna — use both criteria.

3. **Front legs need a wider search zone than other legs.** Front legs are close to the body core and get swallowed by `body_core_dilated`. Create a separate `front_leg_zone = clean & (dt >= 0.5) & (dt <= 6.0)` that doesn't exclude body-adjacent pixels.

4. **Mid legs need wing exclusion.** Wings overlap with the mid-left leg sector. Use `not_wing = (img < bg * 0.58) | (np.abs(dot_lat) < 15)` — wings are lighter than legs.

5. **Proboscis exclusion must be tight.** Use `dot_head > -35` and `|dot_lat| > 25`. Looser values (e.g., -50px) allow hind knee markers to land on the proboscis/pin area around y≈120.

6. **Prevent duplicate base markers.** When searching for bases, pass an exclude_list of previously found base positions. Exclude any pixel within 8px of a prior base. Without this, Front_R_Base and Mid_R_Base converge to the same dark spot.

7. **Search cascade order matters.** Always try `leg_zone & strict_dark` first, then `leg_zone`, then broader fallbacks. Never fall through to `clean` mask for front legs (antennae/wings contaminate).

8. **Manual overrides are necessary.** Even with good heuristics, 5 out of 20 frames needed per-frame coordinate corrections (2-3% of total markers). Keep an OVERRIDES dict in the script for these.

## Mosquito Anatomy Notes (for labeling/debugging)

- Head points upper-right in most frames (~57-59° from horizontal)
- Thorax center at ~(115-119, 62-71) in most frames
- Antennae: thin structures extending from head (dt < 2.5px in distance transform)
- Wings: semi-transparent, lighter than legs (pixel intensity > bg * 0.58), overlap with mid-left leg sector
- Proboscis/pin: extends downward from head at y≈120, within |dot_lat| < 25 of body axis
- Body is ~80-100px long actual, but body_L metric = ~184px (includes antennae + proboscis)
- R-side of mosquito = viewer's LEFT in dorsal view (important for L/R labeling)
- Base markers: 8-28px from thorax center; Knee markers: 18-60px from thorax center
- Front legs: angle ±55-62° from head axis; Mid legs: ±88-90°; Hind legs: ±125-138°
