"""README GIFs: original video | pipeline_mesh step 3 (fused surface) | step 4 (single SAM 3D mesh), side by side, with
a label above each panel. Reads the clean twin videos of tools/twin_video.py (--nolabel):
  eval_output/videos/twin_<sequence>_clean.mp4        original on top, step 4 below (from <sequence>_mesh_nice_known)
  eval_output/videos/twin_<sequence>_step3_clean.mp4  original on top, step 3 below (from <sequence>_mesh_known)
Writes docs/media/twin_<sequence>.gif. Usage (environment sam4d, ffmpeg): python tools/make_readme_gifs.py
"""
import subprocess, sys, tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VID, OUT = ROOT / "eval_output" / "videos", ROOT / "docs" / "media"
# sequence: (source fps, speed-up, GIF fps, panel width)
GIFS = {"input_video": (25, 1, 12, 320), "lap_01_slalom": (30, 1, 12, 320),
        "lap_04_model3_turntable": (30, 3, 10, 300), "lap_03_turntable": (30, 3, 10, 300)}
LABELS = ("Original video", "Step 3: fused surface", "Step 4: one SAM 3D mesh")
BAR = 26


def read(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(f)


def panel(img, w, label):
    h = int(round(img.shape[0] * w / img.shape[1]))
    p = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    bar = np.full((BAR, w, 3), 30, np.uint8)
    cv2.putText(bar, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, p])


for seq, (src_fps, speed, fps, w) in GIFS.items():
    s4, s3 = read(VID / f"twin_{seq}_clean.mp4"), read(VID / f"twin_{seq}_step3_clean.mp4")
    n = min(len(s4), len(s3)); step = src_fps * speed / fps
    frames = []
    for i in np.arange(0, n, step).astype(int):
        real, twin4 = s4[i][:540], s4[i][540:]; twin3 = s3[i][540:]
        gap = np.full((BAR + int(round(540 * w / 960)), 4, 3), 255, np.uint8)
        frames.append(np.hstack([panel(real, w, LABELS[0]), gap, panel(twin3, w, LABELS[1]), gap, panel(twin4, w, LABELS[2])]))
    H, W = frames[0].shape[:2]
    out = OUT / f"twin_{seq}.gif"; OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        mp4 = Path(td) / "a.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                        "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv444p", str(mp4)],
                       input=b"".join(f.tobytes() for f in frames), check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                        "split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                        str(out)], check=True)
    print(f"{out.relative_to(ROOT)}: {W}x{H}, {len(frames)} frames, {out.stat().st_size / 1e6:.1f} MB")
