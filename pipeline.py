"""Code shared by pipeline_points.ipynb and pipeline_mesh.ipynb.

The notebooks explain each step and call these functions; nothing here reads the ground truth except `Scorer`,
which is the benchmark side (it scores the results, it never feeds them).
"""
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from benchmark import data, metrics, video


# ------------------------------------------------------------------------------------------------ small helpers
def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def chamfer(a, b):
    """Symmetric mean nearest-neighbour distance between two small point sets."""
    d = ((a[:, None] - b[None]) ** 2).sum(-1)
    return np.sqrt(d.min(1)).mean() + np.sqrt(d.min(0)).mean()


ROT = {k: Rz(k * np.pi / 2) for k in range(4)}    # the 4 rotations of an object's axes about its vertical axis


def relabel(preds, flip):
    """Same points in the camera, object axes rotated by flip[f] x 90 deg: M -> M R^T, points -> points R^T."""
    return {f: replace(p, M=p.M @ ROT[flip[f]].T, points=p.points @ ROT[flip[f]].T) for f, p in preds.items()}


def tyre_contacts(V):
    """The four tyre contacts of an upright car (z up): the mean of the lowest 1% of the points in each quarter of its
    footprint (front-left, front-right, rear-left, rear-right)."""
    c = (np.percentile(V[:, :2], 2, 0) + np.percentile(V[:, :2], 98, 0)) / 2; q = V[:, :2] - c; out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            s = (np.sign(q[:, 0]) == sx) & (np.sign(q[:, 1]) == sy); z = V[s, 2]
            out.append(V[s][z <= np.percentile(z, 1)].mean(0))
    return np.array(out)


def level_on_wheels(V, iterations=4):
    """A car shape leans if the "up" it was given is a few degrees off (SAM 3D's object axes, seen from one height
    only). Rotation R about the centre o of its 1-99% box that makes the plane through its four tyre contacts
    horizontal (repeated, as the contacts move a little with each rotation): levelled points = (V - o) R^T + o.
    Rotating about the box centre keeps the car where the tracking puts it. Returns R, o and the angle (deg)."""
    o = (np.percentile(V, 1, 0) + np.percentile(V, 99, 0)) / 2; R = np.eye(3); W = V
    for _ in range(iterations):
        P = tyre_contacts(W)
        a, b, _ = np.linalg.lstsq(np.c_[P[:, :2], np.ones(4)], P[:, 2], rcond=None)[0]
        n = np.array([-a, -b, 1.0]); n /= np.linalg.norm(n)            # normal of the contact plane
        k = np.cross(n, [0, 0, 1.0]); s, c = np.linalg.norm(k), n[2]  # rotation taking n onto z (Rodrigues)
        if s < 1e-9:
            break
        k /= s; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        Ri = np.eye(3) + s * Kx + (1 - c) * Kx @ Kx
        W = (W - o) @ Ri.T + o; R = Ri @ R
    return R, o, float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


def repo_path(p):
    return Path(p) if Path(p).is_absolute() else data.ROOT / p


# ------------------------------------------------------------------------------------------------ inputs
def load_inputs(runs, tracks=None, min_frames=4):
    """SAM 3D results of sam3d.ipynb runs (with the SAM 3 masks they were given), calibration, frames. No ground truth.
    Returns {(run, track): {"preds": {frame: Prediction}, "cam", "video", "usable", "info"}}."""
    out = {}
    for run in runs:
        info = json.load(open(data.EVAL_OUTPUT / run / "run_info.json"))
        assert info["camera_mode"] == "known", f"{run}: this method needs the known camera (ground plane)"
        cam = data.load_camera_file(repo_path(info["camera_file"]))
        frames_in = data.Frames(repo_path(info["video_path"]))
        for tr, t_info in info["tracks"].items():
            if tracks is not None and int(tr) not in tracks:
                continue
            preds = metrics.load_reconstructions(data.EVAL_OUTPUT / run / f"track_{int(tr):03d}")
            if len(preds) < min_frames:
                print(f"{run} track {tr}: {len(preds)} frames, too few, skipped"); continue
            out[(run, int(tr))] = {"preds": preds, "cam": cam, "video": frames_in, "usable": t_info["frames"], "info": info}
    return out


# ------------------------------------------------------------------------------------------------ [benchmark] scoring
KEY = ["coverage", "centre err (m)", "depth err (m)", "lateral err (m)", "rot err (deg)", "rot err > 90",
       "L err at true dist (%)", "W err at true dist (%)", "H err at true dist (%)", "reproj IoU",
       "size CV (%)", "step err (m), median", "step err (m), max", "rel rot err (deg), median", "flips",
       "realism PSNR (dB)"]


def number(v):
    try:
        return float(v)
    except ValueError:
        return v                                   # e.g. coverage "20/21"


class Scorer:
    """[benchmark] Scores the steps of a notebook on the runs whose sequence has a ground truth.
    score(step, results) scores one step, compare(...) shows the main numbers side by side, videos(step) saves a video
    of the step for each sequence in eval_output/videos/<video_prefix>_<sequence>_<step number>.mp4.
    Step "0 SAM 3D per frame" is read from the tables baseline.ipynb saved."""

    def __init__(self, runs, inputs, eval_track=0, realism=True, videos=True, video_prefix="pipeline"):
        self.eval_track, self.realism, self.make_videos, self.video_prefix = eval_track, realism, videos, video_prefix
        self.eval = {}                             # the runs that can be scored: their sequence has a ground truth
        for run in runs:
            vp = Path(json.load(open(data.EVAL_OUTPUT / run / "run_info.json"))["video_path"])
            seq = vp.parent.name if vp.name == "rgb" else vp.stem
            if not data.has_ground_truth(seq) or (run, eval_track) not in inputs:
                print(f"{run}: no ground truth for {seq}: processed and saved, not scored"); continue
            self.eval[run] = {"sequence": seq, "short": seq.split("_", 2)[-1], "gt": data.load_ground_truth(seq),
                              "cam": data.load_camera(seq), "usable": inputs[(run, eval_track)]["usable"]}
        self.results, self.per_frame, self.preds = {}, {}, {}
        base_csv = data.EVAL_OUTPUT / "benchmark_results" / "baseline_tables.csv"
        if self.eval and base_csv.exists():
            base = pd.read_csv(base_csv, index_col=[0, 1])
            base.index = base.index.droplevel(0)
            for run in self.eval:
                if run in base:
                    self.results[(self.eval[run]["short"], "0 SAM 3D per frame")] = {k: number(v) for k, v in base[run].items()}

    def score(self, step, results):
        """results: {(run, track): {frame: Prediction}}. Scores the evaluated track of every run with a ground truth."""
        for run, ev in self.eval.items():
            preds = results[(run, self.eval_track)]
            df, _ = metrics.per_frame(preds, ev["gt"], ev["cam"], ev["usable"])
            r = {**metrics.summary(df, ev["gt"], ev["usable"]), **metrics.temporal(df)}
            if self.realism:
                r.update(metrics.realism(preds, ev["gt"], ev["cam"], ev["sequence"], ev["usable"]))
            self.results[(ev["short"], step)] = r; self.per_frame[(run, step)] = df; self.preds[(run, step)] = preds
        return self.compare(step)

    def videos(self, step):
        """[benchmark] The video of a step for every run (see benchmark/video.py), saved in eval_output/videos/."""
        if not self.make_videos:
            return
        for run, ev in self.eval.items():
            name = f"{self.video_prefix}_{ev['sequence']}_{step.split()[0]}.mp4"
            path = video.render(self.preds[(run, step)], ev["sequence"], ev["usable"], video.VIDEOS / name,
                                title=f"{ev['short']}: {step}", df=self.per_frame[(run, step)])
            print("saved:", path.relative_to(data.ROOT))

    def compare(self, *steps):
        """The main numbers of the baseline and of the given steps (all steps if none), one column per sequence and step."""
        if not self.eval:
            return None                            # nothing to score
        steps = steps or sorted({s for _, s in self.results})
        steps = ["0 SAM 3D per frame"] + [s for s in steps if not s.startswith("0 ")]
        cols = [(ev["short"], s) for ev in self.eval.values() for s in steps if (ev["short"], s) in self.results]
        return pd.DataFrame({c: {k: self.results[c].get(k, np.nan) for k in KEY} for c in cols})


# ------------------------------------------------------------------------------------------------ tracking on the ground
DS = 4          # the fit runs at 1/4 resolution
N_FIT = 3000    # model points used in the fit


def silhouette(pc, K, W, H, radius_m):
    """Outline of points in the camera frame: discs of radius_m metres, small gaps closed."""
    p = pc[pc[:, 2] > 0.05]
    uv = np.round(p[:, :2] / p[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).astype(int)
    r = max(1, int(np.ceil(K[0, 0] * radius_m / np.median(p[:, 2]))))
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    sil = np.zeros((H, W), np.uint8); sil[uv[ok, 1], uv[ok, 0]] = 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.morphologyEx(cv2.dilate(sil, k), cv2.MORPH_CLOSE, k).astype(bool)


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / u if u else 0.0


def nelder_mead(fun, x0, step, iters=60):
    n = len(x0); pts = [x0] + [x0 + np.eye(n)[i] * step[i] for i in range(n)]; vals = [fun(x) for x in pts]
    for _ in range(iters):
        o = np.argsort(vals); pts = [pts[i] for i in o]; vals = [vals[i] for i in o]
        cen = np.mean(pts[:-1], 0); xr = cen + (cen - pts[-1]); fr = fun(xr)
        if fr < vals[0]:
            xe = cen + 2 * (cen - pts[-1]); fe = fun(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = cen + 0.5 * (pts[-1] - cen); fc = fun(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0]] + [pts[0] + 0.5 * (q - pts[0]) for q in pts[1:]]; vals = [vals[0]] + [fun(q) for q in pts[1:]]
    i = int(np.argmin(vals)); return pts[i], vals[i]


def parabola_min(xs, vs):
    """Minimum of a parabola through the best grid value and its two neighbours."""
    j = int(np.argmin(vs))
    if 0 < j < len(xs) - 1:
        a, b, c = vs[j - 1], vs[j], vs[j + 1]; den = a - 2 * b + c
        return xs[j] + (0.5 * (xs[j + 1] - xs[j]) * (a - c) / den if den > 0 else 0)
    return xs[j]


class GroundTracker:
    """Fits a fixed model to the SAM 3 masks of one track: per frame x, y, heading on the ground plane,
    one scale and one contact height for the whole video."""

    def __init__(self, preds, X, cam):
        self.cam, self.frames = cam, sorted(preds)
        Rw = {f: cam.R_wc @ preds[f].M for f in self.frames}        # model axes -> world, from SAM 3D (corrected)
        up = np.median([Rw[f].T @ [0, 0, 1] for f in self.frames], 0); up /= np.linalg.norm(up)
        v = np.cross(up, [0, 0, 1.0]); Vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        self.A = np.eye(3) + Vx + Vx @ Vx / (1 + up[2])             # rotates the model's "up" onto the world's
        self.Xu = X @ self.A.T                                       # upright model (normalised units)
        self.zbot = np.percentile(self.Xu[:, 2], 0.1)                # tyre contact, robust to a few stray points
        self.Xfit = self.Xu[np.random.default_rng(0).choice(len(self.Xu), min(N_FIT, len(self.Xu)), replace=False)]
        self.s0 = float(np.median([preds[f].scale for f in self.frames]))
        self.init = {}
        for f in self.frames:                                        # SAM 3D's pose as a starting point
            R = Rw[f] @ self.A.T; c = cam.cam_to_world(preds[f].t[None])[0]
            self.init[f] = np.array([c[0], c[1], np.arctan2(R[1, 0], R[0, 0])])
        self.W, self.H = cam.width // DS, cam.height // DS
        self.Kd = cam.K.copy(); self.Kd[:2] /= DS
        self.masks = {f: cv2.resize(preds[f].mask.astype(np.uint8), (self.W, self.H), interpolation=cv2.INTER_AREA) > 0
                      for f in self.frames}

    def world(self, q, sigma, pts):
        pw = sigma * pts @ Rz(q[2]).T
        pw[:, 0] += q[0]; pw[:, 1] += q[1]; pw[:, 2] += self.cam.ground_z - sigma * self.zbot
        return pw

    def cost(self, q, sigma, f):
        pc = self.cam.world_to_cam(self.world(q, sigma, self.Xfit))
        return 1 - iou(silhouette(pc, self.Kd, self.W, self.H, 0.55 * sigma / 64), self.masks[f])

    def fit_frame(self, f, sigma, prev=None):
        starts = [self.init[f]] + ([prev] if prev is not None else [])
        x0 = min(starts, key=lambda q: self.cost(q, sigma, f))
        return nelder_mead(lambda q: self.cost(q, sigma, f), x0, np.array([0.15, 0.15, np.radians(6)]))

    def fit_scale(self, n_sub=24):
        """One scale for the whole video (x SAM 3D's median), on frames spread over the video."""
        sub = self.frames[:: max(1, len(self.frames) // n_sub)][:n_sub]
        mean_cost = lambda k: np.mean([self.fit_frame(f, k * self.s0)[1] for f in sub])
        ks = [0.80, 0.84, 0.88, 0.92, 0.96, 1.0, 1.04, 1.08, 1.12]
        k = parabola_min(ks, [mean_cost(k) for k in ks])
        ks = [0.97 * k, k, 1.03 * k]                               # refine around the best
        self.sigma = parabola_min(ks, [mean_cost(k) for k in ks]) * self.s0
        return self.sigma / self.s0

    def track(self):
        """x, y, heading in every frame (each starts from SAM 3D's pose or the previous frame's)."""
        q, prev = {}, None
        for f in self.frames:
            prev, c = self.fit_frame(f, self.sigma, prev); q[f] = prev
        return q

    def predictions(self, q, rgb, preds):
        """The model at poses q, in the benchmark's format (camera frame)."""
        R_wc, t_wc = self.cam.R_wc, self.cam.t_wc
        out = {}
        for f, p in q.items():
            M = R_wc.T @ Rz(p[2])
            t = (np.array([p[0], p[1], self.cam.ground_z - self.sigma * self.zbot]) - t_wc) @ R_wc
            out[f] = metrics.Prediction(M=M, points=self.sigma * self.Xu, t=t, scale=self.sigma, rgb=rgb, mask=preds[f].mask)
        return out


# ------------------------------------------------------------------------------------------------ smoothing
def smooth_1d(m, w0, period, iters=8, huber_k=2.0):
    """Minimise sum w (z - m)^2 + lam sum (2nd difference of z)^2, with Huber weights (outliers count less).
    lam puts the half-power point at `period` samples."""
    n = len(m); lam = (2 * np.pi / period) ** -4
    D = np.diff(np.eye(n), 2, axis=0); P = lam * D.T @ D; w = w0.copy()
    for _ in range(iters):
        z = np.linalg.solve(np.diag(w) + P, w * m)
        r = m - z; rv = r[w0 > 0]; s = 1.4826 * np.median(np.abs(rv - np.median(rv))) + 1e-9
        a = np.abs(r) / (huber_k * s); w = w0 * np.where(a <= 1, 1, 1 / np.maximum(a, 1e-9))
    return z


def smooth_positions(q, period):
    """q: {frame: (x, y, heading)} -> same with x, y smoothed over the video's frame numbers (gaps have no weight)."""
    fr = np.array(sorted(q)); idx = fr - fr[0]; n = idx[-1] + 1
    out = {f: q[f].copy() for f in fr}
    w0 = np.zeros(n); w0[idx] = 1
    for j in (0, 1):
        full = np.interp(np.arange(n), idx, [q[f][j] for f in fr])     # starting values in the gaps
        z = smooth_1d(full, w0, period)
        for f, i in zip(fr, idx):
            out[f][j] = z[i]
    return out


# ------------------------------------------------------------------------------------------------ colours from the video
def visible_index(pc, K, W, H, radius_m=0.02):
    """Per pixel, the index of the nearest point drawn there as a disc of ~radius_m metres (-1 = none)."""
    ok = np.flatnonzero(pc[:, 2] > 0.1)
    uv = np.round(pc[ok, :2] / pc[ok, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).astype(int)
    r = max(1, int(round(K[0, 0] * radius_m / np.median(pc[ok, 2]))))
    zb = np.full(H * W, np.inf); idx = np.full(H * W, -1); order = np.argsort(-pc[ok, 2])
    for du in range(-r, r + 1):
        for dv in range(-r, r + 1):
            if du * du + dv * dv > r * r + 1:
                continue
            u, v = uv[order, 0] + du, uv[order, 1] + dv
            k = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            lin = v[k] * W + u[k]; z = pc[ok[order[k]], 2]; upd = z <= zb[lin]
            zb[lin[upd]] = z[upd]; idx[lin[upd]] = ok[order[k]][upd]
    return idx.reshape(H, W)


def photo_colours(preds, video, cam, frames, scale=2):
    """Mean colour of each model point over the given frames (1/scale resolution). Points never seen keep their colour."""
    W, H = cam.width // scale, cam.height // scale
    K = cam.K.copy(); K[:2] /= scale
    p0 = next(iter(preds.values())); n = len(p0.points)
    acc = np.zeros((n, 3)); cnt = np.zeros(n)
    for f in frames:
        p = preds[f]
        idx = visible_index(p.points @ p.M.T + p.t, K, W, H)
        img = cv2.resize(video.image(f), (W, H), interpolation=cv2.INTER_AREA) / 255.0
        m = cv2.erode(cv2.resize(p.mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8)) > 0
        sel = (idx >= 0) & m; ii = idx[sel]
        acc += np.stack([np.bincount(ii, img[sel][:, c], n) for c in range(3)], 1); cnt += np.bincount(ii, None, n)
    rgb = np.where(cnt[:, None] > 0, acc / np.maximum(cnt[:, None], 1), p0.rgb)
    return rgb, (cnt > 0).mean()


# ------------------------------------------------------------------------------------------------ saving (sam3d.ipynb format)
def quat_wxyz(R):
    """Unit quaternion (w, x, y, z) of a rotation matrix, the inverse of data._quat_to_R. SciPy's conversion: the
    former sign trick (copysign of the off-diagonal differences) fails near 180 degrees, where those differences
    vanish (a car driving straight at the camera)."""
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z]) * (1 if w >= 0 else -1)


def save_track(folder, track, preds):
    """One npz per frame in folder/track_NNN/, in the format of sam3d.ipynb (read back by metrics.load_reconstructions)."""
    out = Path(folder) / f"track_{track:03d}"; out.mkdir(parents=True, exist_ok=True)
    for f, p in preds.items():
        R_q = p.M.T @ metrics.FLIP                 # sam3d.ipynb convention: M = FLIP R(q)^T, t = FLIP translation
        assert np.allclose(data._quat_to_R(*quat_wxyz(R_q)), R_q, atol=1e-6)
        np.savez_compressed(out / f"frame_{f:06d}.npz", frame=f, track=track,
                            quat_wxyz=quat_wxyz(R_q).astype(np.float32), translation=(metrics.FLIP @ p.t).astype(np.float32),
                            scale=np.full(3, p.scale, np.float32), xyz_local=(p.points / p.scale).astype(np.float32),
                            rgb=p.rgb.astype(np.float16), mask=np.packbits(p.mask), mask_shape=np.array(p.mask.shape),
                            **({} if p.faces is None else {"faces": p.faces.astype(np.int32)}))
    return out
