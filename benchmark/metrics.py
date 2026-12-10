"""Benchmark metrics.

A method's output is read in the format sam3d.ipynb writes for SAM 3D: one file per frame,
`frame_NNNNNN.npz`, with the object's pose (`quat_wxyz`, `translation`, `scale`, PyTorch3D camera axes), its points
in its own axes (`xyz_local`), their colours (`rgb`) and the mask it was given (`mask`, packed). A method that
outputs a surface also stores its triangles (`faces`, indices into `xyz_local`): then the outline, the realism and
the videos draw the filled triangles instead of a disc per point.

The per-frame 3D, 2D and temporal metrics are those of the previous baseline notebook, unchanged (checked: same numbers). Added:
- `L/W/H at true distance`: the size rescaled as if the object were at its true distance (separates the size error
  from the distance error);
- the size is measured on the occupied voxels (`object_size`), not on a percentile box of the points (November 2026,
  see benchmark/README.md); the former 1-99% box is kept as a secondary column;
- `coverage`: frames with a result / usable frames;
- `realism`: the reconstruction drawn into the empty background vs the real frame, on held-out frames;
- `diagnostics`: distance ratio, implied focal length, reprojection with it (were in the former evaluate.ipynb).

Pose convention: p_cam(OpenCV) = F R(q)^T (scale p_obj) + F t, F = diag(-1, -1, 1), with R(q) the PyTorch3D quaternion
matrix (row-vector convention). The former evaluate.ipynb asserted this formula against pytorch3d.Transform3d.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

from . import data

FLIP = np.diag([-1.0, -1.0, 1.0])          # PyTorch3D camera axes <-> OpenCV camera axes


# ---------------------------------------------------------------- reading a method's output
@dataclass
class Prediction:
    M: np.ndarray        # rotation object axes -> camera (OpenCV)
    points: np.ndarray   # object points in its own axes, metres
    t: np.ndarray        # translation (OpenCV camera frame)
    scale: float         # object scale (sets the size of the discs drawn for its silhouette)
    rgb: np.ndarray      # point colours in [0, 1]
    mask: np.ndarray     # the mask the method was given
    faces: np.ndarray = None   # optional (n, 3) triangles over the points: the object is a surface, drawn filled


def load_reconstructions(folder):
    """{frame: Prediction} from a folder of frame_NNNNNN.npz files."""
    out = {}
    for p in sorted(Path(folder).glob("frame_*.npz")):
        d = np.load(p)
        s = float(d["scale"][0])
        mask = np.unpackbits(d["mask"])[: int(np.prod(d["mask_shape"]))].reshape(d["mask_shape"]).astype(bool)
        rgb = d["rgb"].astype(float)
        out[int(p.stem.split("_")[1])] = Prediction(
            M=FLIP @ data._quat_to_R(*d["quat_wxyz"]).T, points=s * d["xyz_local"].astype(float),
            t=FLIP @ d["translation"], scale=s, rgb=rgb / 255 if rgb.max() > 1 else rgb, mask=mask,
            faces=d["faces"].astype(np.int64) if "faces" in d.files else None)
    return out


# ---------------------------------------------------------------- helpers
def angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def nearest_rotation(A):
    U, _, Vt = np.linalg.svd(A)
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def axis_alignment(preds, gt, frames):
    """One rotation from the method's object axes to the true ones (x forward, y left, z up), the robust mean over
    the frames (frames more than 45 deg away are ignored). Evaluation only: it uses the true poses."""
    Cf = [gt.pose(f)[0].T @ preds[f].M for f in frames]
    C = nearest_rotation(sum(Cf))
    for _ in range(5):
        inl = [c for c in Cf if angle_deg(c @ C.T) < 45]
        if inl:
            C = nearest_rotation(sum(inl))
    return C


def silhouette(pts_cam, scale, depth, cam):
    """Silhouette of a point cloud with the true camera: each point a disc about 0.75 SAM 3D voxel (scale / 64) wide,
    then small gaps closed (same as the previous baseline notebook, written with OpenCV)."""
    p = pts_cam[pts_cam[:, 2] > 0.01]
    uv = np.round(cam.project(p)).astype(int)
    r = max(1, int(np.ceil(0.75 * cam.K[0, 0] * (scale / 64) / depth)))
    sil = np.zeros((cam.height, cam.width), np.uint8)
    for du in range(-r, r + 1):
        for dv in range(-r, r + 1):
            if du * du + dv * dv <= r * r:
                u, v = uv[:, 0] + du, uv[:, 1] + dv
                ok = (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
                sil[v[ok], u[ok]] = 1
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    return cv2.erode(cv2.dilate(sil, k), k).astype(bool)


def _faces_in_front(uv, faces, z):
    """Triangles in front of the camera and their projections (uv). All of them are kept: the meshes are not closed
    and their winding is not known, so facing the camera cannot be told reliably; drawing far ones first (draw_mesh)
    and filling every one (mesh_silhouette) give the right picture anyway."""
    faces = faces[(z[faces] > 0.01).all(1)]
    return faces, uv[faces]


def _project_K(pts_cam, K):
    z = np.where(pts_cam[:, 2] > 0.01, pts_cam[:, 2], 0.01)
    return pts_cam[:, :2] / z[:, None] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


def mesh_silhouette(pts_cam, faces, K, width, height):
    """Silhouette of a surface (camera frame): every triangle filled. One triangle at a time:
    cv2.fillPoly with many polygons uses an even-odd rule, so overlapping triangles would cancel out."""
    _, T = _faces_in_front(_project_K(pts_cam, K), faces, pts_cam[:, 2])
    sil = np.zeros((height, width), np.uint8)
    for t in np.round(T * 8).astype(np.int32):            # 3 bits of sub-pixel precision
        cv2.fillConvexPoly(sil, t, 1, lineType=cv2.LINE_8, shift=3)
    return sil.astype(bool)


def outline(p, pts_cam, depth, cam):
    """The silhouette of a prediction with a camera: filled triangles if it has faces, else discs (`silhouette`)."""
    if p.faces is None:
        return silhouette(pts_cam, p.scale, depth, cam)
    return mesh_silhouette(pts_cam, p.faces, cam.K, cam.width, cam.height)


def compare(a, b):
    """IoU, precision (a on b) and recall (b covered by a)."""
    inter = np.logical_and(a, b).sum(); union = np.logical_or(a, b).sum()
    return (inter / union if union else 0.0, inter / a.sum() if a.sum() else 0.0, inter / b.sum() if b.sum() else 0.0)


# ---------------------------------------------------------------- object size
SIZE_VOXEL_M = 0.05          # voxel edge, at the object's true scale
SIZE_MIN_PART = 0.02         # a connected part counts if it has at least this fraction of the occupied voxels


def object_size(pts):
    """Length, width, height (along the true axes) of an object's points, in metres at the true scale.

    The points are put in 5 cm voxels; parts smaller than 2% of the occupied voxels (stray points) are dropped; the
    size is the full extent of the points left. Unlike a percentile box, it does not depend on how many points a part
    has: a thin roll bar with few points counts as much as the body."""
    v = np.floor(pts / SIZE_VOXEL_M).astype(int); v -= v.min(0)
    occ = np.zeros(v.max(0) + 1, bool); occ[tuple(v.T)] = True
    lab, _ = ndimage.label(occ, structure=np.ones((3, 3, 3)))
    parts = np.bincount(lab.ravel())[1:]
    keep = np.isin(lab[tuple(v.T)], np.flatnonzero(parts >= SIZE_MIN_PART * occ.sum()) + 1)
    return np.ptp(pts[keep], 0)


# ---------------------------------------------------------------- per-frame metrics
def per_frame(preds, gt, cam, frames, C=None):
    """One row per frame with a result. Returns (table, C)."""
    frames = [f for f in frames if f in preds]
    C = axis_alignment(preds, gt, frames) if C is None else C
    heading = lambda R: np.degrees(np.arctan2(*(cam.R_wc @ R[:, 0])[[1, 0]]))
    rows = []
    for f in frames:
        p = preds[f]; R_true, c_true = gt.pose(f)
        pts = p.points @ C.T                                   # points in the true object axes
        lo, hi = np.percentile(pts, [1, 99], axis=0); size, c_obj = hi - lo, (lo + hi) / 2
        R_pred = p.M @ C.T; c_pred = R_pred @ c_obj + p.t
        err = c_pred - c_true; ray = c_true / np.linalg.norm(c_true)
        k = np.linalg.norm(c_true) / np.linalg.norm(c_pred)    # size as if at the true distance
        box, size = size, object_size(pts * k) / k              # former 1-99% box; size on the occupied voxels
        pts_cam = (pts - c_obj) @ R_pred.T + c_pred
        rep = outline(p, pts_cam, c_pred[2], cam)
        true_m = gt.mask(f, (cam.height, cam.width))
        # focal length the method implicitly used: the one that makes its points span the mask it was given
        ys, xs = np.where(p.mask); q = pts_cam[pts_cam[:, 2] > 0.01]; xn, yn = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]
        f_eff = np.mean([np.ptp(xs) / np.ptp(xn), np.ptp(ys) / np.ptp(yn)])
        own = data.Camera(K=np.array([[f_eff, 0, cam.K[0, 2]], [0, f_eff, cam.K[1, 2]], [0, 0, 1]]), width=cam.width,
                          height=cam.height, R_wc=cam.R_wc, t_wc=cam.t_wc, ground_z=cam.ground_z)
        row = {"frame": f, "trans_err_m": np.linalg.norm(err), "depth_err_m": c_pred[2] - c_true[2],
               "lateral_err_m": np.linalg.norm(err - err.dot(ray) * ray), "rot_err_deg": angle_deg(R_pred.T @ R_true),
               "heading_err_deg": (heading(R_pred) - heading(R_true) + 180) % 360 - 180,
               "L_pred_m": size[0], "W_pred_m": size[1], "H_pred_m": size[2],
               "L_true_dist_m": k * size[0], "W_true_dist_m": k * size[1], "H_true_dist_m": k * size[2],
               "L_box_true_dist_m": k * box[0], "W_box_true_dist_m": k * box[1], "H_box_true_dist_m": k * box[2],
               "dist_ratio": k, "focal_ratio": f_eff / cam.K[0, 0],
               "reproj_iou_own_focal": compare(outline(p, pts_cam, c_pred[2], own), true_m)[0]}
        for name, (a, b) in {"sam3_vs_true": (p.mask, true_m), "reproj_vs_true": (rep, true_m), "reproj_vs_sam3": (rep, p.mask)}.items():
            row[f"{name}_iou"], row[f"{name}_precision"], row[f"{name}_recall"] = compare(a, b)
        row["_R_pred"], row["_c_pred"], row["_R_true"], row["_c_true"] = R_pred, c_pred, R_true, c_true
        rows.append(row)
    return pd.DataFrame(rows).set_index("frame"), C


# ---------------------------------------------------------------- tables
def summary(df, gt, usable):
    L, W, H = gt.size_lwh
    pct = lambda col, true: 100 * (df[col].median() / true - 1)
    return {"frames": len(df), "coverage": f"{len(df)}/{len(usable)}",
            "mask IoU": df.sam3_vs_true_iou.median(), "centre err (m)": df.trans_err_m.median(),
            "depth err (m)": df.depth_err_m.median(), "lateral err (m)": df.lateral_err_m.median(),
            "rot err (deg)": df.rot_err_deg.median(), "|heading err| (deg)": df.heading_err_deg.abs().median(),
            "rot err > 90": int((df.rot_err_deg > 90).sum()),
            "L err (%)": pct("L_pred_m", L), "W err (%)": pct("W_pred_m", W), "H err (%)": pct("H_pred_m", H),
            "L err at true dist (%)": pct("L_true_dist_m", L), "W err at true dist (%)": pct("W_true_dist_m", W),
            "H err at true dist (%)": pct("H_true_dist_m", H), "reproj IoU": df.reproj_vs_true_iou.median(),
            "L err at true dist, 1-99% box (%)": pct("L_box_true_dist_m", L),
            "W err at true dist, 1-99% box (%)": pct("W_box_true_dist_m", W),
            "H err at true dist, 1-99% box (%)": pct("H_box_true_dist_m", H)}


def diagnostics(df):
    """Why a result is off (from the former evaluate.ipynb): distance ratio true / predicted (scale error), focal
    length the method implicitly used / true one, and the reprojection drawn with that implicit focal length (how well
    the reconstruction explains its own mask, independently of the camera it assumed)."""
    return {"dist ratio (true/pred)": df.dist_ratio.median(), "focal ratio (implied/true)": df.focal_ratio.median(),
            "reproj IoU, own focal": df.reproj_iou_own_focal.median()}


def masks_table(df):
    out = {}
    for name, label in (("sam3_vs_true", "SAM 3 vs true"), ("reproj_vs_true", "reproj vs true"), ("reproj_vs_sam3", "reproj vs SAM 3")):
        for k in ("iou", "precision", "recall"):
            out[(label, k)] = df[f"{name}_{k}"].median()
    return out


def temporal(df):
    """Over consecutive frames (pairs further apart than the usual spacing, where frames are missing, are left out)."""
    frames = df.index.values
    step = np.median(np.diff(frames))
    pairs = [i for i in range(len(frames) - 1) if frames[i + 1] - frames[i] == step]
    cp, ct, Rp, Rt = df._c_pred.values, df._c_true.values, df._R_pred.values, df._R_true.values
    step_err = [np.linalg.norm((cp[i + 1] - cp[i]) - (ct[i + 1] - ct[i])) for i in pairs]
    rel = [angle_deg((Rp[i].T @ Rp[i + 1]).T @ (Rt[i].T @ Rt[i + 1])) for i in pairs]
    return {"pairs": len(pairs), "size CV (%)": 100 * df.L_pred_m.std() / df.L_pred_m.mean(),
            "step err (m), median": np.median(step_err), "step err (m), max": np.max(step_err),
            "rel rot err (deg), median": np.median(rel), "flips": int(np.sum(np.array(rel) > 90))}


# ---------------------------------------------------------------- realism
CACHE = data.EVAL_OUTPUT / "benchmark_cache"


def empty_background(sequence, cam, gt, scale=2):
    """The scene without the car, at 1/scale resolution: per-pixel median of frames where the car is not there
    (the true masks say where it is: evaluation only), inpainted where the car never moves away. Cached."""
    W, H = cam.width // scale, cam.height // scale
    path = CACHE / f"{sequence}_background_{W}.png"
    if path.exists():
        return cv2.imread(str(path))[..., ::-1]
    frames = data.all_frames(sequence); pool = frames[:: max(1, len(frames) // 60)]
    stack = np.zeros((len(pool), H, W, 3), np.float32); free = np.zeros((len(pool), H, W), bool)
    for i, f in enumerate(pool):
        stack[i] = cv2.resize(data.frame_image(sequence, f), (W, H), interpolation=cv2.INTER_AREA)
        car = cv2.dilate(gt.mask(f, (cam.height, cam.width)).astype(np.uint8), np.ones((25, 25), np.uint8))
        free[i] = cv2.resize(car, (W, H), interpolation=cv2.INTER_NEAREST) == 0
    bg = np.zeros((H, W, 3), np.float32)
    for y in range(0, H, 60):                              # in blocks of rows, to keep memory low
        blk = stack[:, y:y + 60].copy(); blk[~free[:, y:y + 60]] = np.nan
        with np.errstate(all="ignore"):
            bg[y:y + 60] = np.nanmedian(blk, 0)
    never = np.isnan(bg[..., 0]); bg = np.nan_to_num(bg).astype(np.uint8)
    if never.any():
        bg = cv2.inpaint(bg, never.astype(np.uint8), 7, cv2.INPAINT_TELEA)
    CACHE.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(path), bg[..., ::-1])
    return bg


def draw_points(img, K, pts_cam, rgb, radius_m=0.025):
    """Draw points (camera frame) as z-buffered discs of about radius_m metres."""
    H, W = img.shape[:2]
    ok = pts_cam[:, 2] > 0.1; p, c = pts_cam[ok], (np.clip(rgb[ok], 0, 1) * 255).astype(np.uint8)
    uv = np.round(p[:, :2] / p[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).astype(int)
    r = max(1, int(round(K[0, 0] * radius_m / np.median(p[:, 2]))))
    zbuf = np.full(H * W, np.inf); out = img.reshape(-1, 3).copy()
    order = np.argsort(-p[:, 2])                           # far first, near last
    for du in range(-r, r + 1):
        for dv in range(-r, r + 1):
            if du * du + dv * dv > r * r + 1: continue
            u, v = uv[order, 0] + du, uv[order, 1] + dv
            k = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            lin = v[k] * W + u[k]; z = p[order[k], 2]; col = c[order[k]]
            upd = z <= zbuf[lin]
            zbuf[lin[upd]] = z[upd]; out[lin[upd]] = col[upd]
    return out.reshape(H, W, 3)


def draw_mesh(img, K, pts_cam, faces, rgb):
    """Draw a surface (camera frame) with the painter's algorithm: far triangles first, each with the mean colour of
    its three points."""
    faces, T = _faces_in_front(_project_K(pts_cam, K), faces, pts_cam[:, 2])
    col = (np.clip(rgb[faces].mean(1), 0, 1) * 255).astype(np.uint8)
    T = np.round(T * 8).astype(np.int32); out = img.copy()
    for i in np.argsort(-pts_cam[faces, 2].mean(1)):
        cv2.fillConvexPoly(out, T[i], tuple(int(c) for c in col[i]), lineType=cv2.LINE_8, shift=3)
    return out


def draw(img, K, pts_cam, p, radius_m=0.025):
    """Draw a prediction (its points already in the camera frame): filled triangles if it has faces, else discs."""
    if p.faces is None:
        return draw_points(img, K, pts_cam, p.rgb, radius_m)
    return draw_mesh(img, K, pts_cam, p.faces, p.rgb)


def realism(preds, gt, cam, sequence, usable, scale=2):
    """PSNR (dB) of the reconstruction drawn into the empty background vs the real frame, in a box around the car
    (true mask + 20 px), at 1/scale resolution, median over the held-out frames."""
    bg = empty_background(sequence, cam, gt, scale)
    K = cam.K.copy(); K[:2] /= scale; H, W = bg.shape[:2]
    psnr = []
    for f in data.heldout_frames(usable):
        if f not in preds: continue
        p = preds[f]; pts = p.points @ p.M.T + p.t
        real = cv2.resize(data.frame_image(sequence, f), (W, H), interpolation=cv2.INTER_AREA)
        car = cv2.dilate(gt.mask(f, (cam.height, cam.width)).astype(np.uint8), np.ones((25, 25), np.uint8))
        car = cv2.resize(car, (W, H), interpolation=cv2.INTER_NEAREST) > 0
        plate = real.copy(); plate[car] = bg[car]                         # the real frame with the car removed
        img = draw(plate, K, pts, p)
        ys, xs = np.where(cv2.resize(gt.mask(f, (cam.height, cam.width)).astype(np.uint8), (W, H)) > 0)
        y0, y1, x0, x1 = max(0, ys.min() - 20), ys.max() + 20, max(0, xs.min() - 20), xs.max() + 20
        d = img[y0:y1, x0:x1].astype(float) - real[y0:y1, x0:x1]
        psnr.append(10 * np.log10(255 ** 2 / max(np.mean(d ** 2), 1e-9)))
    return {"held-out frames": len(psnr), "realism PSNR (dB)": float(np.median(psnr)) if psnr else np.nan}
