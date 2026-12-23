"""Figures of the paper from the rendered videos of the sam4d repository (eval_output/videos/).

twin_<sequence>.mp4: original frame on top, digital twin below (tools/twin_video.py), 960x540 each.
compare_mesh_<sequence>.mp4: pipeline_points | pipeline_mesh step 3 | step 4 (pipeline_mesh.ipynb), with the true
(green) and predicted (orange) boxes.
Usage (environment sam4d): python make_figures.py [~/fm/sam4d]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
VID = REPO / "eval_output" / "videos"; OUT = Path(__file__).resolve().parent
SEQS = {"lap_04_model3_turntable": "Model 3 turntable", "lap_03_turntable": "Kraken turntable",
        "lap_01_slalom": "Kraken slalom", "input_video": "real traffic video"}


def read(path):
    cap, fr = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    return fr


def car_box(top, bottom, pad=0.25, aspect=4 / 3):
    """Box around what differs between the twin half and the median of the twin video (the drawn cars)."""
    d = np.abs(bottom.astype(int) - BG.astype(int)).max(2) > 35
    d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    H, W = d.shape
    if not d.any():
        return 0, 0, W, H
    ys, xs = np.where(d); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = (x1 - x0) * (1 + 2 * pad), (y1 - y0) * (1 + 2 * pad)
    w, h = max(w, h * aspect), max(h, w / aspect)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = min(w, W), min(h, H)
    x0 = int(np.clip(cx - w / 2, 0, W - w)); y0 = int(np.clip(cy - h / 2, 0, H - h))
    return x0, y0, int(w), int(h)


def tile(frame, box=None, size=(400, 300)):
    top, bottom = frame[:540], frame[540:]
    x, y, w, h = box or car_box(top, bottom)
    return [cv2.resize(p[y:y + h, x:x + w], size, interpolation=cv2.INTER_AREA) for p in (top, bottom)]


def sep(img, px=6):
    return cv2.copyMakeBorder(img, px // 2, px // 2, px // 2, px // 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))


main_cols = {}
for seq, name in SEQS.items():
    p = VID / f"twin_{seq}_clean.mp4"
    if not p.exists():
        print("missing", p.name); continue
    frames = read(p)
    BG = np.median(np.stack([f[540:] for f in frames[:: max(1, len(frames) // 40)]]), 0).astype(np.uint8)
    full = seq == "input_video"                       # several cars: whole frame instead of a crop
    pick = lambda i: (tile(frames[i], (0, 0, 960, 540), (480, 270)) if full else tile(frames[i]))
    # main figure: one moment per sequence
    i = len(frames) // 3
    main_cols[seq] = pick(i)
    # appendix: six moments, original row over twin row
    idx = np.linspace(0, len(frames) - 1, 6 if not full else 4).round().astype(int)
    tiles = [pick(i) for i in idx]
    strip = np.vstack([np.hstack([sep(t[0]) for t in tiles]), np.hstack([sep(t[1]) for t in tiles])])
    cv2.imwrite(str(OUT / f"appendix_twin_{seq}.jpg"), strip, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("written", f"appendix_twin_{seq}.jpg", "frames", idx.tolist())
    c = VID / f"compare_mesh_{seq}.mp4"
    if c.exists():
        cf = read(c); j = np.linspace(0, len(cf) - 1, 4)[1:3].round().astype(int)
        cv2.imwrite(str(OUT / f"appendix_compare_{seq}.jpg"), np.hstack([sep(cf[k]) for k in j]),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("written", f"appendix_compare_{seq}.jpg")

def points_vs_surface(seq, i, size=(320, 240), green_only=False):
    """From compare_mesh_<seq>.mp4 (rows: pipeline_points, pipeline_mesh step 3, step 4; columns: real frame, camera
    view, side view; 480x270 panels with a 22 px title bar): the real frame and the three camera views, cropped around
    the drawn boxes (green true, orange predicted)."""
    cf = read(VID / f"compare_mesh_{seq}.mp4"); im = cf[min(i, len(cf) - 1)]
    panels = [im[22:270, 0:480]] + [im[270 * r + 22:270 * (r + 1), 480:960] for r in range(3)]
    hsv = cv2.cvtColor(panels[1], cv2.COLOR_BGR2HSV)
    green = (hsv[..., 0] > 40) & (hsv[..., 0] < 85)
    if green_only:      # orange cones in the scene: the green (true) box only
        box = green & (hsv[..., 1] > 70) & (hsv[..., 2] > 70)
    else:               # green (true) and orange (predicted) boxes
        box = (hsv[..., 1] > 150) & (hsv[..., 2] > 150) & (green | ((hsv[..., 0] > 5) & (hsv[..., 0] < 25)))
    ys, xs = np.where(box)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = (x1 - x0) * (1.6 if green_only else 1.3), (y1 - y0) * (1.6 if green_only else 1.3); w, h = max(w, h * 4 / 3), max(h, w * 3 / 4)
    w, h = min(w, 480), min(h, 248); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0 = int(np.clip(cx - w / 2, 0, 480 - w)); y0 = int(np.clip(cy - h / 2, 0, 248 - h))
    return [cv2.resize(p[y0:y0 + int(h), x0:x0 + int(w)], size, interpolation=cv2.INTER_AREA) for p in panels]


pvs = {"lap_04_model3_turntable": 25, "lap_03_turntable": 40, "lap_01_slalom": 12}
if all((VID / f"compare_mesh_{s}.mp4").exists() for s in pvs):
    cols = [points_vs_surface(s, i, green_only=(s == "lap_01_slalom")) for s, i in pvs.items()]
    grid = np.vstack([np.hstack([sep(c[r]) for c in cols]) for r in range(4)])
    cv2.imwrite(str(OUT / "points_vs_surface.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 92]); print("written points_vs_surface.jpg")

def display_vs_fused(seq, idx, size):
    """Rows: real frame, pipeline_mesh step 3 (fused surface), step 4 (one SAM 3D mesh); columns: moments idx.
    From twin_<seq>_step3_clean.mp4 and twin_<seq>_clean.mp4, cropped around the drawn vehicles (same box per column)."""
    global BG
    s3, s4 = read(VID / f"twin_{seq}_step3_clean.mp4"), read(VID / f"twin_{seq}_clean.mp4")
    BG = np.median(np.stack([f[540:] for f in s4[:: max(1, len(s4) // 40)]]), 0).astype(np.uint8)
    cols = []
    for i in idx:
        box = car_box(s4[i][:540], s4[i][540:], pad=0.15, aspect=size[0] / size[1])
        x, y, w, h = box
        crop = lambda im: cv2.resize(im[y:y + h, x:x + w], size, interpolation=cv2.INTER_AREA)
        cols.append([crop(s4[i][:540]), crop(s3[i][540:]), crop(s4[i][540:])])
    return np.vstack([np.hstack([sep(c[r]) for c in cols]) for r in range(3)])


for seq, idx, size, name in (("lap_04_model3_turntable", (60, 250, 490), (400, 300), "appendix_display_model3.jpg"),
                             ("input_video", (80,), (720, 405), "appendix_display_traffic.jpg")):
    if (VID / f"twin_{seq}_step3_clean.mp4").exists() and (VID / f"twin_{seq}_clean.mp4").exists():
        cv2.imwrite(str(OUT / name), display_vs_fused(seq, idx, size), [cv2.IMWRITE_JPEG_QUALITY, 92]); print("written", name)

sim = [s for s in ("lap_04_model3_turntable", "lap_03_turntable", "lap_01_slalom") if s in main_cols]
if sim:
    fig = np.vstack([np.hstack([sep(main_cols[s][0]) for s in sim]), np.hstack([sep(main_cols[s][1]) for s in sim])])
    cv2.imwrite(str(OUT / "twin_simulated.jpg"), fig, [cv2.IMWRITE_JPEG_QUALITY, 92]); print("written twin_simulated.jpg")
if "input_video" in main_cols:
    t = main_cols["input_video"]
    cv2.imwrite(str(OUT / "twin_traffic.jpg"), np.hstack([sep(t[0]), sep(t[1])]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("written twin_traffic.jpg")
