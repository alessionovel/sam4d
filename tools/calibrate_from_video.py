"""Approximate camera calibration of a static road camera from its own video (no ground truth, no calibration target).

1. The empty road: per-pixel median of the frames of a window (the moving cars disappear).
2. MoGe (the depth model SAM 3D uses, v1): field of view and an up-to-scale point map of that image.
3. The ground plane: RANSAC on the points of the lower part of the image.
4. The scale: MoGe v1 has none. The lane markings are found (bright, unsaturated pixels on the plane), their lateral
   positions across the road are clustered into lines, and the median spacing of adjacent lines is set to LANE_M
   metres (3.5 m by default, a standard lane). Everything metric (camera height, car sizes, distances) follows from it.
5. camera.json in the format of benchmark/data.py: K, the camera pose in a world with z up and the ground at z = 0.

Usage (environment .venv-sam3d, GPU): python tools/calibrate_from_video.py <video> <first frame> <last frame> <out dir>
       [--lane 3.5]. Writes <out dir>/camera.json, background.png and calib_check.png (1 m grid, lane lines found).
"""
import json, sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import data

video, f0, f1, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
LANE_M = float(sys.argv[sys.argv.index("--lane") + 1]) if "--lane" in sys.argv else 3.5
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

# 1. empty road
FR = data.Frames(video)
frames = [f for f in range(f0, f1 + 1, max(1, (f1 - f0) // 60)) if f in FR]
bg = np.median(np.stack([FR.image(f) for f in frames]), 0).astype(np.uint8)
H, W = bg.shape[:2]
cv2.imwrite(str(out / "background.png"), bg[..., ::-1])

# 2. MoGe v1
from moge.model.v1 import MoGeModel
model = MoGeModel.from_pretrained("Ruicheng/moge-vitl").cuda().eval()
with torch.no_grad():
    o = model.infer(torch.from_numpy(bg).float().permute(2, 0, 1).div(255).cuda())
P = o["points"].cpu().numpy(); valid = o["mask"].cpu().numpy().astype(bool)
Kn = o["intrinsics"].cpu().numpy()
K = np.array([[Kn[0, 0] * W, 0, Kn[0, 2] * W], [0, Kn[1, 1] * H, Kn[1, 2] * H], [0, 0, 1.0]])
print(f"MoGe: fx {K[0, 0]:.0f} px, horizontal FOV {np.degrees(2 * np.arctan(W / 2 / K[0, 0])):.1f} deg")

# 3. ground plane, RANSAC on the lower 55% of the image
yy, xx = np.mgrid[0:H, 0:W]
cand = valid & (yy > 0.45 * H)
pts = P[cand]; pts = pts[rng.choice(len(pts), min(60000, len(pts)), replace=False)]
best = (0, None)
for _ in range(2000):
    a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
    n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
    if nn < 1e-9:
        continue
    n /= nn; d = -n @ a
    inl = np.abs(pts @ n + d) < 0.01 * np.median(np.linalg.norm(pts, axis=1))
    if inl.sum() > best[0]:
        best = (inl.sum(), inl)
q = pts[best[1]]; c0 = q.mean(0)
n = np.linalg.svd(q - c0, full_matrices=False)[2][-1]; d = -n @ c0
if d < 0:                                         # normal towards the camera (camera at the origin): "up"
    n, d = -n, -d
print(f"ground plane: {best[0]} / {len(pts)} inliers, camera {d:.3f} MoGe units above it")

# rays of all pixels and their hits on the plane (MoGe units)
rays = np.stack([(xx + 0.5 - K[0, 2]) / K[0, 0], (yy + 0.5 - K[1, 2]) / K[1, 1], np.ones((H, W))], -1)
den = rays @ n
with np.errstate(divide="ignore", invalid="ignore"):
    tg = np.where(den < -1e-6, -d / den, np.nan)
G = rays * tg[..., None]                          # ground point of each pixel (nan above the horizon)

# 4. scale from the lane markings
hsv = cv2.cvtColor(bg, cv2.COLOR_RGB2HSV)
white = (hsv[..., 2] > 170) & (hsv[..., 1] < 45) & (yy > 0.35 * H) & np.isfinite(tg)
on_plane = np.isfinite(P[..., 0]) & (np.abs(P @ n + d) < 0.03 * np.linalg.norm(np.nan_to_num(P), axis=-1))
white &= on_plane
# keep thin marks painted on the road: darker, unsaturated road surface on both sides (drops curbs, poles, foliage)
V_, S_ = hsv[..., 2].astype(int), hsv[..., 1].astype(int)
for s in (25, -25):
    sv, ss = np.roll(V_, s, axis=1), np.roll(S_, s, axis=1)
    white &= (sv < V_ - 40) & (sv > 60) & (ss < 45)
wp = G[white]
fwd = np.linalg.svd(wp - wp.mean(0), full_matrices=False)[2][0]; fwd -= (fwd @ n) * n; fwd /= np.linalg.norm(fwd)   # along the road
if fwd[2] < 0:                                     # pointing away from the camera
    fwd = -fwd
side = np.cross(n, fwd)
lat = wp @ side
hist, edges = np.histogram(lat, bins=400)
k = cv2.GaussianBlur(hist.astype(np.float32)[None], (1, 7), 0)[0]
cand_pk = [i for i in range(2, len(k) - 2) if k[i] == k[i - 2:i + 3].max() and k[i] > 0]
strongest = sorted(cand_pk, key=lambda i: -k[i])[:4]           # the four lines of a three-lane carriageway
peaks = np.array(sorted(0.5 * (edges[i] + edges[i + 1]) for i in strongest))
gaps = np.diff(peaks)
lane_units = float(np.median(gaps))
scale = LANE_M / lane_units
print(f"lane lines across the road at {np.round(peaks / lane_units * LANE_M, 2)} m; spacing {lane_units:.3f} units "
      f"-> {scale:.2f} m per unit; camera height {scale * d:.2f} m")

# 5. camera.json: world z up, ground z = 0, x along the road, camera above the origin
z_w = n; x_w = fwd; y_w = np.cross(z_w, x_w)
R_cw = np.stack([x_w, y_w, z_w])                  # rows: world axes in camera coordinates (world <- camera: R_wc = R_cw)
R_wc = R_cw
cam = {"width": W, "height": H, "K": K.tolist(), "distortion": "none (estimated, ideal pinhole)",
       "world": {"position_m": [0.0, 0.0, float(scale * d)], "R_world_from_cam_opencv": R_wc.tolist()},
       "ground_z": 0.0,
       "estimated": {"method": "tools/calibrate_from_video.py: MoGe v1 field of view, RANSAC ground plane, scale from "
                               f"lane spacing = {LANE_M} m", "video": str(video), "frames": [f0, f1],
                     "lane_lines_m": (peaks / lane_units * LANE_M).round(3).tolist(), "hfov_deg":
                     float(np.degrees(2 * np.arctan(W / 2 / K[0, 0])))}}
json.dump(cam, open(out / "camera.json", "w"), indent=1)

# check image: 1 m grid on the ground (world), the lane lines found (green)
c = data.load_camera_file(out / "camera.json")
img = bg.copy()
gx = np.arange(0, 120, 1.0); gy = np.arange(-25, 25.01, 1.0)
for X in gx:
    for a, b in ((np.array([X, gy[0], 0]), np.array([X, gy[-1], 0])),):
        seg = np.linspace(a, b, 200); pc = c.world_to_cam(seg); ok = pc[:, 2] > 0.5
        uv = c.project(pc[ok]).astype(int)
        for u1, u2 in zip(uv[:-1], uv[1:]):
            cv2.line(img, tuple(u1), tuple(u2), (255, 0, 255) if X % 10 == 0 else (255, 140, 255), 2 if X % 10 == 0 else 1)
for Y in gy:
    seg = np.linspace([0, Y, 0], [120, Y, 0], 400); pc = c.world_to_cam(seg); ok = pc[:, 2] > 0.5
    uv = c.project(pc[ok]).astype(int)
    for u1, u2 in zip(uv[:-1], uv[1:]):
        cv2.line(img, tuple(u1), tuple(u2), (255, 140, 255), 1)
img[white] = (0, 255, 0)
cv2.putText(img, f"camera {scale * d:.1f} m above the ground, hFOV {cam['estimated']['hfov_deg']:.0f} deg, grid 1 m",
            (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
cv2.imwrite(str(out / "calib_check.png"), img[..., ::-1])
print("written:", out / "camera.json", out / "calib_check.png")
