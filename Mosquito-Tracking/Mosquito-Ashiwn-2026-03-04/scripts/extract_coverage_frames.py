#!/usr/bin/env python
"""
Extract candidate frames for NEW labeling from the coverage-gap videos
(000008 and 000018 -- the two lowest-confidence videos that have ZERO
training frames).

This stages frames into labeled-data/<video>/ as PNGs. It does NOT label
them and does NOT touch any existing CollectedData_Ashiwn.* file. After
running, a human opens each folder in the napari labeling GUI (see CLAUDE.md)
and labels the new frames, then re-runs create_training_dataset + train.

Two modes:
  * kmeans  (default): diversity sampling across the whole video. Good first
    pass for videos with no labels at all.
  * outlier: deeplabcut.extract_outlier_frames -- pulls frames where the
    current best-890 model is least consistent (needs the per-video
    prediction .h5 to already exist, which it does for 000008/000018).

The target videos must be registered in config.yaml's video_sets (they are,
0..19 are all listed). Each video's .mp4 lives under OneDrive_1_3-31-2026/.

Usage (run inside the project conda env):
   /opt/anaconda3/envs/DEEPLABCUT/bin/python scripts/extract_coverage_frames.py kmeans   8
   /opt/anaconda3/envs/DEEPLABCUT/bin/python scripts/extract_coverage_frames.py outlier  8

NOTE: this is SLOW (reads the full 20k-frame video) and is intentionally NOT
run automatically. Invoke it deliberately when you are ready to label.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, os.pardir))
ROOT = os.path.abspath(os.path.join(PROJECT, os.pardir))
CONFIG = os.path.join(PROJECT, "config.yaml")

# Coverage-gap videos (verified weakest by mean model confidence, 0 training frames).
VIDEO_DIR = os.path.join(ROOT, "OneDrive_1_3-31-2026")
TARGETS = {
    8:  os.path.join(VIDEO_DIR, "Mosquito-Cam_m2_id12_000008.mp4"),
    18: os.path.join(VIDEO_DIR, "Mosquito-Cam_m2_id12_000018.mp4"),
}
# IMPORTANT: the number of frames extracted per video is controlled by
# `numframes2pick` in config.yaml, NOT by this script. Set it (e.g. to 25)
# before running so each coverage-gap video contributes ~25 -> ~50 new frames.


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "kmeans"
    which = [int(sys.argv[2])] if len(sys.argv) > 2 else sorted(TARGETS)
    videos = [TARGETS[i] for i in which]
    for v in videos:
        if not os.path.exists(v):
            sys.exit("Video not found: %s" % v)

    import deeplabcut

    if mode == "kmeans":
        print("kmeans extraction (count set by config numframes2pick) from: %s" % videos)
        deeplabcut.extract_frames(
            CONFIG,
            mode="automatic",
            algo="kmeans",
            userfeedback=False,
            videos_list=videos,
        )
    elif mode == "outlier":
        # Requires existing per-video predictions (best-890.h5). Pulls the
        # frames where the model is least temporally consistent -> exactly the
        # frames worth labeling to close the coverage gap.
        print("outlier extraction from: %s" % videos)
        deeplabcut.extract_outlier_frames(
            CONFIG,
            videos,
            outlieralgorithm="jump",
            automatic=True,
        )
    else:
        sys.exit("Unknown mode %r (use 'kmeans' or 'outlier')" % mode)

    print("\nDone. New PNGs are under labeled-data/<video>/.")
    print("Next: open each folder in the napari GUI (see CLAUDE.md) and label,")
    print("then create_training_dataset + train_network.")


if __name__ == "__main__":
    main()
