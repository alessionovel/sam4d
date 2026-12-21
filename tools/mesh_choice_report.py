"""Which selection rule picks the best single mesh? Reads eval_output/mesh_choice/<sequence>_clip<NN>.csv
(tools/mesh_choice.py). For each rule and sequence: the frame whose mesh it picks, and that mesh's rank among all
candidates under three ground-truth judges on the held-out frames: realism PSNR (average colour), SSIM (structure),
LPIPS (perceptual, closest to people's judgement). With <sequence>_step3.csv, also the step 3 surface (reference).
Usage: python tools/mesh_choice_report.py [suffix=10, e.g. 10_video_f120000]"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import data

CLIP = sys.argv[1] if len(sys.argv) > 1 else "10"
SEQS = ["lap_01_slalom", "lap_03_turntable", "lap_04_model3_turntable"]
JUDGES = {"realism": ("true_realism_db", True), "SSIM": ("true_ssim", True), "LPIPS": ("true_lpips", False)}
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)


def rank(s, high=True):
    return s.rank(ascending=not high)


def rules(df):
    n = len(df); k = max(5, n // 5)
    short_s, short_m = df.nsmallest(k, "surf_dist_m"), df.nsmallest(k, "medoid_dist_m")
    pair = lambda d, a, ha, b, hb: (rank(d[a], ha) + rank(d[b], hb)).idxmin()
    return {
        "outline only (pipeline_mesh step 4 today)": df.sel_iou.idxmax(),
        "medoid (idea 1)": df.medoid_dist_m.idxmin(),
        "closest to the merged surface (idea 1b)": df.surf_dist_m.idxmin(),
        "outline + raw colours": pair(df, "sel_iou", True, "sel_psnr_raw", True),
        "SSIM vs the video": df.sel_ssim.idxmax(),
        "LPIPS vs the video": df.sel_lpips.idxmin(),
        "outline + LPIPS": pair(df, "sel_iou", True, "sel_lpips", False),
        "medoid shortlist, then LPIPS (idea 3)": short_m.sel_lpips.idxmin(),
        "surface shortlist, then LPIPS (idea 3b)": short_s.sel_lpips.idxmin(),
    }


rows, corr = [], []
for seq in SEQS:
    p = data.EVAL_OUTPUT / "mesh_choice" / f"{seq}_clip{CLIP}.csv"
    if not p.exists():
        print("missing", p.name); continue
    df = pd.read_csv(p, index_col=0); n = len(df); short = seq.split("_", 2)[-1]
    best = {j: (df[c].idxmax() if hi else df[c].idxmin()) for j, (c, hi) in JUDGES.items()}
    ref = data.EVAL_OUTPUT / "mesh_choice" / f"{seq}_step3.csv"
    if ref.exists():
        r3 = pd.read_csv(ref).iloc[0]; r = {"sequence": short, "rule": "= step 3 merged surface (reference)", "frame": -1}
        for j, (c, hi) in JUDGES.items():
            better = (df[c] > r3[c]).sum() if hi else (df[c] < r3[c]).sum()
            r[f"{j} rank"] = f"{better + 1}/{n + 1}"
        r.update({"realism dB": r3.true_realism_db, "SSIM": r3.true_ssim, "LPIPS": r3.true_lpips}); rows.append(r)
    for name, f in {**rules(df), **{f"* best by {j} (oracle)": b for j, b in best.items()}}.items():
        r = {"sequence": short, "rule": name, "frame": int(f)}
        for j, (c, hi) in JUDGES.items():
            r[f"{j} rank"] = f"{int(rank(df[c], hi)[f])}/{n}"
        r.update({"realism dB": df.true_realism_db[f], "SSIM": df.true_ssim[f], "LPIPS": df.true_lpips[f]})
        rows.append(r)
    for s in ("surf_dist_m", "medoid_dist_m", "sel_iou", "sel_psnr_raw", "sel_ssim", "sel_lpips"):
        corr.append({"sequence": short, "score": s, **{j: df[s].corr(df[c], method="spearman") for j, (c, _) in JUDGES.items()}})

print("Spearman correlation of each selection score (even frames, no ground truth) with each judge (held-out frames).")
print("Good: positive for realism and SSIM, negative for LPIPS (lower is better); distances flip the sign.\n")
print(pd.DataFrame(corr).set_index(["sequence", "score"]).round(2).unstack(0).to_string())
print()
print(pd.DataFrame(rows).set_index(["sequence", "rule"]).round(3).to_string())
