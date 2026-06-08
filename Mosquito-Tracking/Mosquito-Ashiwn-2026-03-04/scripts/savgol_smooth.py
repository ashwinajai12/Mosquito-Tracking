#!/usr/bin/env python
"""
Likelihood-weighted Savitzky-Golay smoothing of best-890 prediction trajectories.

Zero-retrain post-processing. Reads a full-video DLC prediction .h5 (the
"...best-890.h5" produced by analyze_videos) and writes NEW files:
    <input_stem>_smoothed.h5
    <input_stem>_smoothed.csv
It NEVER overwrites the original prediction files.

Method (per keypoint, per coordinate x/y):
  1. Treat low-likelihood frames (lik < LIK_FLOOR) as missing and linearly
     interpolate across them first, so the polynomial fit is not dragged by
     spurious low-confidence jumps. This is the "likelihood-weighted" step:
     confident points anchor the trajectory, unconfident ones are bridged.
  2. Apply a Savitzky-Golay filter (window WIN, polyorder POLY) to the
     interpolated series.
  3. Likelihood is passed through unchanged.

Reports median frame-to-frame jitter (median |delta| between consecutive
frames) before vs after, per keypoint and overall.

Usage:
   /opt/anaconda3/envs/DEEPLABCUT/bin/python scripts/savgol_smooth.py <input.h5> [more.h5 ...]
If no path is given it defaults to the cropped 000000 demo file.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, os.pardir))
ROOT = os.path.abspath(os.path.join(PROJECT, os.pardir))
DEFAULT_INPUT = os.path.join(
    ROOT, "roi_crop", "data",
    "Mosquito-Cam_m2_id12_000000_croppedDLC_Resnet50_MosquitoMar4shuffle1_snapshot_best-890.h5",
)

WIN = 7        # Savitzky-Golay window (odd)
POLY = 3       # polynomial order
LIK_FLOOR = 0.60   # below this a point is bridged by interpolation before smoothing


def interp_lowconf(arr, lik):
    """Linear-interpolate positions where likelihood < LIK_FLOOR."""
    a = arr.astype(float).copy()
    bad = (lik < LIK_FLOOR) | ~np.isfinite(a)
    if bad.all():
        return a
    idx = np.arange(len(a))
    good = ~bad
    a[bad] = np.interp(idx[bad], idx[good], a[good])
    return a


def jitter(series):
    """Median and p99 absolute frame-to-frame change."""
    d = np.abs(np.diff(series))
    d = d[np.isfinite(d)]
    if not d.size:
        return float("nan"), float("nan")
    return float(np.median(d)), float(np.percentile(d, 99))


def smooth_file(path):
    if not os.path.exists(path):
        print("SKIP (missing):", path)
        return
    df = pd.read_hdf(path)
    out = df.copy()
    cols = df.columns
    has_ind = "individuals" in (cols.names or [])
    bps = list(dict.fromkeys(cols.get_level_values("bodyparts")))
    win = WIN if df.shape[0] >= WIN else (df.shape[0] // 2 * 2 - 1)
    if win < POLY + 2:
        print("Too few frames to smooth:", path)
        return

    jit_before, jit_after = [], []
    p99_before, p99_after = [], []
    for bp in bps:
        # locate the (…, bp, coord) columns regardless of individuals level
        def col(coord):
            for c in cols:
                if c[cols.names.index("bodyparts")] == bp and c[-1] == coord:
                    return c
            return None
        cx, cy, cl = col("x"), col("y"), col("likelihood")
        lik = df[cl].to_numpy(dtype=float)
        for c in (cx, cy):
            raw = df[c].to_numpy(dtype=float)
            mb, pb = jitter(raw)
            jit_before.append(mb); p99_before.append(pb)
            interp = interp_lowconf(raw, lik)
            sm = savgol_filter(interp, window_length=win, polyorder=POLY, mode="interp")
            out[c] = sm
            ma, pa = jitter(sm)
            jit_after.append(ma); p99_after.append(pa)
        # likelihood passthrough (already copied)

    stem = path[:-3] if path.endswith(".h5") else path
    out_h5 = stem + "_smoothed.h5"
    out_csv = stem + "_smoothed.csv"
    out.to_hdf(out_h5, key="df_with_missing", mode="w")
    out.to_csv(out_csv)

    jb = np.nanmedian(jit_before)
    ja = np.nanmedian(jit_after)
    pb = np.nanmedian(p99_before)
    pa = np.nanmedian(p99_after)
    print("-" * 70)
    print("Input :", os.path.basename(path))
    print("Frames: %d   window=%d  poly=%d  lik_floor=%.2f" % (df.shape[0], win, POLY, LIK_FLOOR))
    print("Median frame-to-frame jitter (px): before=%.3f  after=%.3f  (-%.0f%%)"
          % (jb, ja, 100 * (1 - ja / jb) if jb else 0))
    print("p99 frame-to-frame jump  (px): before=%.3f  after=%.3f  (-%.0f%%)"
          % (pb, pa, 100 * (1 - pa / pb) if pb else 0))
    print("Wrote:", os.path.basename(out_h5))
    print("       ", os.path.basename(out_csv))


def main():
    paths = sys.argv[1:] or [DEFAULT_INPUT]
    for p in paths:
        smooth_file(p)


if __name__ == "__main__":
    main()
