"""Videos to check a result by eye (evaluation only: they use the ground truth).

One video per result, one row of three panels per frame:
1. the real frame, around the car;
2. the reconstruction drawn into the scene without the car, seen from the real camera;
3. the scene seen from the side (a virtual camera that follows the car, at 90 degrees from the real one and from
   above): errors along the real camera's line of sight, invisible in panel 2, show up here as shifts. Ground grid
   every metre.

Panels 2 and 3 also show the true box of the car (green) and the predicted one (orange: centre, size and axes as the
benchmark measures them), each with an arrow towards its front; panel 3 shows the true and predicted paths so far.
"""
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from . import data, metrics

GREEN, ORANGE, GRID, SKY = (60, 200, 60), (255, 140, 0), (205, 205, 205), (235, 235, 235)
VIDEOS = data.EVAL_OUTPUT / "videos"


def _look_at(pos, target):
    """World -> camera rotation (OpenCV axes) of a camera at pos looking at target, world z up."""
    fwd = (target - pos) / np.linalg.norm(target - pos)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    return np.stack([right, np.cross(fwd, right), fwd])


def _box_corners(R, c, size):
    """8 corners (camera frame) of a box with axes R (columns: forward, left, up), centre c, size (L, W, H)."""
    s = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * size
    return s @ R.T + c


_EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def _project(K, p):
    return p[:, :2] / p[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


def _lines(img, K, a, b, colour, width=1):
    """Draw 3D segments a[i]-b[i] (camera frame), skipping those behind the camera."""
    ok = (a[:, 2] > 0.1) & (b[:, 2] > 0.1)
    for p, q in zip(_project(K, a[ok]), _project(K, b[ok])):
        cv2.line(img, tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)), colour, width, cv2.LINE_AA)


def _box(img, K, corners, colour, width=2):
    _lines(img, K, corners[[e[0] for e in _EDGES]], corners[[e[1] for e in _EDGES]], colour, width)


def _arrow(img, K, R, c, size, colour, width=2):
    """Arrow from the box centre to the middle of its front face."""
    a, b = c, c + R[:, 0] * size[0] * 0.75
    if a[2] > 0.1 and b[2] > 0.1:
        p, q = _project(K, np.stack([a, b]))
        cv2.arrowedLine(img, tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)), colour, width, cv2.LINE_AA, tipLength=0.25)


def _label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def write_mp4(frames, path, fps):
    """H.264 mp4 (plays in notebooks and browsers) with ffmpeg if available, otherwise OpenCV's mp4v."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    H, W = frames[0].shape[:2]
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
               "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p", str(path)]
        subprocess.run(cmd, input=b"".join(np.ascontiguousarray(f).tobytes() for f in frames), check=True)
    else:
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        for f in frames:
            vw.write(f[..., ::-1])
        vw.release()
    return path


def render(preds, sequence, usable, path, title="", fps=4, panel_w=480, df=None):
    """Video of a result (see the module docstring). preds: {frame: Prediction}; usable: the frames to score
    (as for metrics.per_frame); df: the table of metrics.per_frame if already computed."""
    cam, gt = data.load_camera(sequence), data.load_ground_truth(sequence)
    if df is None:
        df, _ = metrics.per_frame(preds, gt, cam, usable)
    frames = list(df.index)
    ph = int(round(panel_w * 9 / 16)) // 2 * 2
    scale = 2
    bg = metrics.empty_background(sequence, cam, gt, scale)
    K2 = cam.K.copy(); K2[:2] /= scale; H2, W2 = bg.shape[:2]

    # panels 1-2: a fixed crop around everywhere the car goes (16:9)
    boxes = []
    for f in frames:
        ys, xs = np.where(gt.mask(f, (cam.height, cam.width)))
        if len(xs):
            boxes.append([xs.min(), ys.min(), xs.max(), ys.max()])
    x0, y0, x1, y1 = np.array(boxes).min(0)[:2].tolist() + np.array(boxes).max(0)[2:].tolist()
    cx, cy = (x0 + x1) / 2 / scale, (y0 + y1) / 2 / scale
    w = max((x1 - x0) / scale * 1.3, (y1 - y0) / scale * 1.3 * 16 / 9, 160); h = w * 9 / 16
    w, h = min(w, W2), min(h, H2)
    cx, cy = np.clip(cx, w / 2, W2 - w / 2), np.clip(cy, h / 2, H2 - h / 2)
    crop = (int(cy - h / 2), int(cy + h / 2), int(cx - w / 2), int(cx + w / 2))

    # panel 3: a virtual camera that follows the true car, at 90 deg from the real one and 35 deg above the ground;
    # it frames the car and the predicted one (up to 8 m away)
    c_true_w = np.array([cam.cam_to_world(df._c_true[f][None])[0] for f in frames])
    half = float(np.clip(gt.size_lwh[0] / 2 + np.percentile(df.trans_err_m, 90) + 1, 3, 9))
    side = cam.t_wc[:2] - c_true_w[:, :2].mean(0); side = np.array([-side[1], side[0]]) / np.linalg.norm(side)
    hfov, el = np.radians(45), np.radians(35)
    dist = half / np.tan(hfov / 2) * 1.1
    fv = panel_w / 2 / np.tan(hfov / 2)
    Kv = np.array([[fv, 0, panel_w / 2], [0, fv, ph / 2], [0, 0, 1]])

    out, trail_t, trail_p = [], [], []
    size_p = lambda f: df.loc[f, ["L_pred_m", "W_pred_m", "H_pred_m"]].values.astype(float)
    for f in frames:
        p = preds[f]; pts = p.points @ p.M.T + p.t
        R_t, c_t = df._R_true[f], df._c_true[f]; R_p, c_p = df._R_pred[f], df._c_pred[f]
        real = cv2.resize(data.frame_image(sequence, f), (W2, H2), interpolation=cv2.INTER_AREA)
        car = cv2.dilate(gt.mask(f, (cam.height, cam.width)).astype(np.uint8), np.ones((25, 25), np.uint8))
        car = cv2.resize(car, (W2, H2), interpolation=cv2.INTER_NEAREST) > 0
        plate = real.copy(); plate[car] = bg[car]
        rec = metrics.draw_points(plate, K2, pts, p.rgb)
        _box(rec, K2, _box_corners(R_t, c_t, gt.size_lwh), GREEN, 1)
        _box(rec, K2, _box_corners(R_p, c_p, size_p(f)), ORANGE, 1)
        _arrow(rec, K2, R_t, c_t, gt.size_lwh, GREEN); _arrow(rec, K2, R_p, c_p, size_p(f), ORANGE)
        a, b, c, d = crop
        panel1 = cv2.resize(real[a:b, c:d], (panel_w, ph), interpolation=cv2.INTER_AREA)
        panel2 = cv2.resize(rec[a:b, c:d], (panel_w, ph), interpolation=cv2.INTER_AREA)

        target = np.r_[cam.cam_to_world(c_t[None])[0][:2], cam.ground_z]
        pos = target + dist * np.r_[np.cos(el) * side, np.sin(el)]
        R_vw = _look_at(pos, target)
        to_v = lambda p_cam: (cam.cam_to_world(p_cam) - pos) @ R_vw.T
        view = np.full((ph, panel_w, 3), SKY, np.uint8)                  # ground grid every metre
        g = np.arange(-np.ceil(2 * half), np.ceil(2 * half) + 1); x0g, y0g = np.round(target[:2])
        ga = [[x0g + v, y0g + g[0], target[2]] for v in g] + [[x0g + g[0], y0g + v, target[2]] for v in g]
        gb = [[x0g + v, y0g + g[-1], target[2]] for v in g] + [[x0g + g[-1], y0g + v, target[2]] for v in g]
        _lines(view, Kv, (np.array(ga) - pos) @ R_vw.T, (np.array(gb) - pos) @ R_vw.T, GRID)
        view = metrics.draw_points(view, Kv, to_v(pts), p.rgb, radius_m=0.03)
        trail_t.append(c_t); trail_p.append(c_p)                         # paths so far (camera frame)
        if len(trail_t) > 1:
            _lines(view, Kv, to_v(np.array(trail_t[:-1])), to_v(np.array(trail_t[1:])), GREEN, 2)
            _lines(view, Kv, to_v(np.array(trail_p[:-1])), to_v(np.array(trail_p[1:])), ORANGE, 2)
        Rv = lambda R: R_vw @ cam.R_wc @ R                         # axes in the virtual camera
        _box(view, Kv, to_v(_box_corners(R_t, c_t, gt.size_lwh)), GREEN, 2)
        _box(view, Kv, to_v(_box_corners(R_p, c_p, size_p(f))), ORANGE, 2)
        _arrow(view, Kv, Rv(R_t), to_v(c_t[None])[0], gt.size_lwh, GREEN); _arrow(view, Kv, Rv(R_p), to_v(c_p[None])[0], size_p(f), ORANGE)

        err = df.loc[f]
        _label(panel1, f"{title}  frame {f}")
        _label(panel2, f"camera view   centre err {err.trans_err_m:.2f} m   rot err {err.rot_err_deg:.0f} deg")
        _label(view, "side view   green: true   orange: predicted")
        out.append(np.hstack([panel1, panel2, view]))
    return write_mp4(out, path, fps)


def show(path, width=960):
    """The video inside the notebook (embedded, so it plays in VS Code and Jupyter)."""
    from IPython.display import Video
    return Video(str(path), embed=True, width=width, html_attributes="controls loop")
