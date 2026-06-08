#!/usr/bin/env python
"""
QC label checker for the Mosquito DLC project.

READ-ONLY. Never writes to / overwrites any CollectedData_Ashiwn.* ground-truth
files. It only reads the labels (and, optionally, the eval predictions) and writes
a QC report under ../reports/.

It produces TWO independent signals, reported separately:

  Section A -- GEOMETRY (ground truth only)
     Per-leg Base->Knee limb length. Flags:
       * COLLAPSED: limb length < COLLAPSE_PX (knee stacked on base; the classic
         "occluded joint force-guessed on top of the base" error).
       * OUTLIER:   limb length is a robust outlier vs that leg's own distribution
         (|x - median| > OUTLIER_MAD_K * 1.4826 * MAD).
     Catches the front-leg problem without needing the model.

  Section B -- MODEL DISAGREEMENT (ground truth vs best-890 eval predictions)
     For frames present in the evaluation .h5, flags keypoints where the model
     disagrees with the label by > DISAGREE_PX AND the model is confident
     (likelihood >= CONF_HI). High confidence + large error => the LABEL is the
     likely culprit (relabel). Low confidence + large error is reported separately
     as "hard/occluded" (-> candidate for more training data, not necessarily a
     label bug). Catches swaps/mislabels that geometry cannot (e.g. a Base<->Knee
     cross-swap keeps limb length normal).

Run (use the project conda env's python):
   /opt/anaconda3/envs/DEEPLABCUT/bin/python scripts/qc_label_check.py
"""
import os
import sys
import glob
import numpy as np
import pandas as pd

# ---- config / thresholds -------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, os.pardir))
LABELED = os.path.join(PROJECT, "labeled-data")
REPORTS = os.path.join(PROJECT, "reports")
EVAL_H5 = os.path.join(
    PROJECT,
    "evaluation-results-pytorch/iteration-1/MosquitoMar4-trainset95shuffle1/"
    "DLC_Resnet50_MosquitoMar4shuffle1_snapshot_best-890.h5",
)

COLLAPSE_PX = 5.0      # limb length below this == collapsed (knee on base)
OUTLIER_MAD_K = 3.5    # robust z threshold for limb-length outliers
DISAGREE_PX = 10.0     # pred-vs-GT distance to flag in Section B
CONF_HI = 0.80         # model confident -> label is the likely culprit
CONF_LO = 0.60         # model unsure -> hard/occluded frame (coverage)

LEG_PAIRS = [
    ("Front_R", "Front_R_Base", "Front_R_Knee"),
    ("Front_L", "Front_L_Base", "Front_L_Knee"),
    ("Mid_R",   "Mid_R_Base",   "Mid_R_Knee"),
    ("Mid_L",   "Mid_L_Base",   "Mid_L_Knee"),
    ("Hind_R",  "Hind_R_Base",  "Hind_R_Knee"),
    ("Hind_L",  "Hind_L_Base",  "Hind_L_Knee"),
]


def _norm(idx):
    if isinstance(idx, tuple):
        return "/".join(str(p) for p in idx)
    return str(idx).replace("\\", "/")


def load_labels():
    """Concatenate every CollectedData_Ashiwn.h5 found under labeled-data/."""
    frames = []
    for h5 in sorted(glob.glob(os.path.join(LABELED, "*", "CollectedData_Ashiwn.h5"))):
        d = pd.read_hdf(h5)
        d.index = [_norm(i) for i in d.index]
        frames.append(d)
    if not frames:
        sys.exit("No CollectedData_Ashiwn.h5 files found under %s" % LABELED)
    df = pd.concat(frames)
    return df


def video_of(frame_path):
    parts = frame_path.split("/")
    for p in parts:
        if p.startswith("Mosquito-Cam"):
            return p
    return parts[-2] if len(parts) >= 2 else "?"


def dist(df, sc, frame, bp_a, bp_b):
    ax, ay = df.loc[frame, (sc, bp_a, "x")], df.loc[frame, (sc, bp_a, "y")]
    bx, by = df.loc[frame, (sc, bp_b, "x")], df.loc[frame, (sc, bp_b, "y")]
    return float(np.hypot(ax - bx, ay - by))


def section_a(df):
    sc = df.columns.get_level_values(0)[0]
    rows = []
    summary = []
    for name, base, knee in LEG_PAIRS:
        L = np.hypot(df[(sc, base, "x")] - df[(sc, knee, "x")],
                     df[(sc, base, "y")] - df[(sc, knee, "y")])
        med = float(L.median())
        mad = float(np.median(np.abs(L - med)))
        rstd = 1.4826 * mad if mad > 0 else 0.0
        summary.append((name, float(L.mean()), float(L.std()), float(L.min()),
                        float(L.max()), int((L < COLLAPSE_PX).sum())))
        for frame, val in L.items():
            reasons = []
            if val < COLLAPSE_PX:
                reasons.append("COLLAPSED(<%.0fpx)" % COLLAPSE_PX)
            if rstd > 0 and abs(val - med) > OUTLIER_MAD_K * rstd:
                reasons.append("OUTLIER(robust_z=%.1f)" % (abs(val - med) / rstd))
            if reasons:
                rows.append({
                    "section": "A_geometry",
                    "video": video_of(frame),
                    "frame": frame.split("/")[-1],
                    "keypoint": "%s_Knee" % name,
                    "metric": "limb_len=%.2fpx" % val,
                    "leg_median": "%.2f" % med,
                    "why": "+".join(reasons),
                    "frame_path": frame,
                })
    return rows, summary


def section_b(df):
    if not os.path.exists(EVAL_H5):
        print("[Section B] eval h5 not found, skipping:", EVAL_H5)
        return [], None
    pred = pd.read_hdf(EVAL_H5)
    pred.index = [_norm(i) for i in pred.index]
    if "individuals" in (pred.columns.names or []):
        pred.columns = pred.columns.droplevel("individuals")
    gsc = df.columns.get_level_values(0)[0]
    psc = pred.columns.get_level_values(0)[0]
    bps = list(dict.fromkeys(df.columns.get_level_values(1)))
    common = sorted(set(df.index) & set(pred.index))
    rows = []
    for f in common:
        for bp in bps:
            gx, gy = df.loc[f, (gsc, bp, "x")], df.loc[f, (gsc, bp, "y")]
            px, py = pred.loc[f, (psc, bp, "x")], pred.loc[f, (psc, bp, "y")]
            lik = float(pred.loc[f, (psc, bp, "likelihood")])
            err = float(np.hypot(gx - px, gy - py))
            if err < DISAGREE_PX:
                continue
            if lik >= CONF_HI:
                why = "LIKELY_LABEL_ERROR (model confident lik=%.2f, err=%.1fpx)" % (lik, err)
            elif lik < CONF_LO:
                why = "HARD/OCCLUDED (model unsure lik=%.2f, err=%.1fpx -> coverage)" % (lik, err)
            else:
                why = "AMBIGUOUS (lik=%.2f, err=%.1fpx)" % (lik, err)
            rows.append({
                "section": "B_model_disagreement",
                "video": video_of(f),
                "frame": f.split("/")[-1],
                "keypoint": bp,
                "metric": "err=%.1fpx" % err,
                "leg_median": "lik=%.2f" % lik,
                "why": why,
                "frame_path": f,
            })
    return rows, len(common)


def main():
    os.makedirs(REPORTS, exist_ok=True)
    df = load_labels()
    sc = df.columns.get_level_values(0)[0]
    n_frames = df.shape[0]
    n_cells = int(df.size)
    n_nan = int(df.isna().sum().sum())

    a_rows, a_summary = section_a(df)
    b_rows, n_common = section_b(df)

    all_rows = a_rows + b_rows
    out_csv = os.path.join(REPORTS, "qc_label_report.csv")
    pd.DataFrame(all_rows, columns=[
        "section", "video", "frame", "keypoint", "metric", "leg_median",
        "why", "frame_path"]).to_csv(out_csv, index=False)

    # ---- printed summary --------------------------------------------------
    print("=" * 78)
    print("QC LABEL CHECK  (READ-ONLY)")
    print("=" * 78)
    print("Labeled frames: %d   cells: %d   NaN cells: %d" % (n_frames, n_cells, n_nan))
    print("Videos with labels: %s" % ", ".join(sorted(df.index.map(video_of).unique())))
    print()
    print("--- Section A: per-leg Base->Knee limb length (ground truth) ---")
    print("%-8s %8s %8s %8s %8s %8s" % ("leg", "mean", "std", "min", "max", "n<5px"))
    for name, mean, std, mn, mx, ncol in a_summary:
        flag = "  <== SUSPECT" if (std > mean or ncol > 0) else ""
        print("%-8s %8.2f %8.2f %8.2f %8.2f %8d%s" % (name, mean, std, mn, mx, ncol, flag))
    a_collapsed = sum(1 for r in a_rows if "COLLAPSED" in r["why"])
    print("\nSection A flagged %d keypoint-frames (%d collapsed, %d outliers)."
          % (len(a_rows), a_collapsed, len(a_rows) - a_collapsed))

    print("\n--- Section B: model disagreement (best-890 vs ground truth) ---")
    if n_common is None:
        print("  (skipped: no eval h5)")
    else:
        lab = sum(1 for r in b_rows if "LIKELY_LABEL_ERROR" in r["why"])
        hard = sum(1 for r in b_rows if "HARD/OCCLUDED" in r["why"])
        amb = len(b_rows) - lab - hard
        print("  frames compared: %d   flagged keypoint-frames: %d" % (n_common, len(b_rows)))
        print("  -> LIKELY LABEL ERROR (relabel): %d" % lab)
        print("  -> HARD/OCCLUDED (coverage):     %d" % hard)
        print("  -> ambiguous:                    %d" % amb)
        print("\n  Top likely-label-error frames (relabel these first):")
        for r in sorted([r for r in b_rows if "LIKELY_LABEL_ERROR" in r["why"]],
                        key=lambda r: -float(r["metric"].split("=")[1].rstrip("px")))[:12]:
            print("    %-28s %-14s %-12s %s"
                  % (r["video"], r["frame"], r["metric"], r["why"]))

    print("\nFull report CSV: %s" % out_csv)


if __name__ == "__main__":
    main()
