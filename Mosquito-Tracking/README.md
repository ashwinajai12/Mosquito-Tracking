# Mosquito Pose Estimation (DeepLabCut)

Markerless pose estimation of mosquito leg joints — **14 keypoints** (6 legs × {Base, Knee} +
Head + Abdomen_tip) on 192×192 grayscale high-speed video (999 fps), using DeepLabCut 3.0
(PyTorch, ResNet-50). Current model: **test RMSE 2.66 px, mAP 94.72**.

📄 **Start with [`HANDOFF.md`](HANDOFF.md)** — full project state, the key finding (the accuracy
bottleneck is label quality, not preprocessing), the prioritized next steps, and tooling.
See [`CLAUDE.md`](CLAUDE.md) for the bodypart scheme, anatomy notes, and the DLC command reference.

## Repository layout
```
Mosquito-Ashiwn-2026-03-04/    DeepLabCut project
  config.yaml                  project config (14 keypoints, ResNet-50, pytorch)
  labeled-data/                hand-labeled ground truth (4 videos, 190 frames)
  training-datasets/           shuffle/training data (iteration-1)
  dlc-models-pytorch/          model configs + training logs (weights excluded — see below)
  scripts/                     qc_label_check.py, savgol_smooth.py, extract_coverage_frames.py
  reports/                     QC report + smoothing before/after plot
analyzed-videos/               24 prediction CSVs (x, y, likelihood per keypoint, all 20 videos)
```

## Not in this repo (large binaries, shared separately)
Excluded via `.gitignore` to keep the repo light:
- The 20 DLC overlay videos (`*_p60_labeled.mp4`, ~1 GB) and the raw source videos.
- The trained model weights (`snapshot-best-890.pt`, ~93 MB).

The **prediction CSVs are included** (`analyzed-videos/*.csv`) — they carry the same
`x, y, likelihood` coordinates as the overlay videos.

## Setup
```bash
conda env create -f DEEPLABCUT.yaml   # or: conda activate DEEPLABCUT
```
Then follow the workflow in `HANDOFF.md` (relabel → retrain → evaluate).
