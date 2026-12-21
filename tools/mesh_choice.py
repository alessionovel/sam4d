"""Which single SAM 3D mesh to show for a car: an experiment on top of pipeline_mesh.ipynb (step 4).

For every frame's SAM 3D mesh (a candidate), placed on the car of pipeline_mesh step 3 (its poses and its surface):
  1. align it to the step 3 surface (ICP: rotation, shift, one scale per axis within +-CLIP of a common one);
  2. selection scores, WITHOUT the ground truth, on the even usable frames only (the odd ones are the realism's):
     - typicality: distance to the step 3 surface (`surf_dist`), median distance to the other candidates (`medoid_dist`);
     - video: outline IoU with the SAM 3 masks (`sel_iou`, what step 4 uses), and the colours drawn into the real
       frame vs the frame, after a per-frame gain and offset per channel (`sel_psnr_gain`; `sel_psnr_raw` without);
  3. [benchmark] the oracle: the benchmark's own numbers with the true poses and masks (centre, rotation, sizes,
     reprojection IoU vs the true mask on every usable frame, realism PSNR on the held-out frames).

Inputs: eval_output/<sequence>_mesh_known/ (pipeline_mesh step 3), eval_output/meshes/<sequence>_sam3d_known/
(SAM 3D's meshes, the *_camera.glb ones). Output: eval_output/mesh_choice/<sequence>_clip<NN>.csv, one row per candidate.
CPU only, environment sam4d plus PyTorch (CPU) and lpips for the perceptual scores (pip install torch lpips).
Usage: python tools/mesh_choice.py <sequence> [clip] [--frames N] [--faces N] [--video-colours] [--procs N]
       python tools/mesh_choice.py <sequence> --step3     (the same judges on pipeline_mesh step 3, the reference)
Experiment, not part of the pipeline: results and conclusions in README (History and results).
"""
import json, sys, time
import multiprocessing as mp
from dataclasses import replace
from pathlib import Path

import cv2
import fast_simplification
import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import data, metrics
from pipeline import photo_colours

MESH_FACES = int(sys.argv[sys.argv.index("--faces") + 1]) if "--faces" in sys.argv else 20000   # pipeline_mesh: step 4 is the same from 20 000 to all
VIDEO_COLOURS = "--video-colours" in sys.argv   # recolour every candidate from the video (as step 3 / pipeline_points step 5)
SCALE = 2               # selection renders at 1/2 resolution, like the realism
N_SAMPLE = 4000

seq = sys.argv[1]
CLIP = float(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 0.10
LIMIT = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else None
run = f"{seq}_sam3d_known"
OUT = data.EVAL_OUTPUT / "mesh_choice"; OUT.mkdir(exist_ok=True)

cam = data.load_camera(seq)
STEP3 = metrics.load_reconstructions(data.EVAL_OUTPUT / f"{seq}_mesh_known" / "track_000")
USABLE = sorted(STEP3)
HELD = set(data.heldout_frames(USABLE))
SEL = [f for f in USABLE if f not in HELD]                      # selection frames: the even usable ones
S = STEP3[USABLE[0]].points                                     # step 3 surface, metres, object axes (same every frame)
rng = np.random.default_rng(0)
S_s = S[rng.choice(len(S), min(N_SAMPLE, len(S)), replace=False)]
Kd = cam.K.copy(); Kd[:2] /= SCALE; Wd, Hd = cam.width // SCALE, cam.height // SCALE
MESH_DIR = data.EVAL_OUTPUT / "meshes" / run / "track_000"


# ------------------------------------------------------------------ alignment (as pipeline_mesh step 4)
def umeyama(src, dst):
    ms, md_ = src.mean(0), dst.mean(0); a, b = src - ms, dst - md_
    U, Sg, Vt = np.linalg.svd(b.T @ a / len(a)); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt; s = np.trace(np.diag(Sg) @ D) / (a ** 2).sum(1).mean()
    return s, R, md_ - s * R @ ms


def align(Sx, T, clip, iters=25):
    """pipeline_mesh's ICP: one common scale first, then one per axis within +-clip of it; 20% farthest pairs ignored."""
    r = np.random.default_rng(0)
    s_ = Sx[r.choice(len(Sx), min(4000, len(Sx)), replace=False)]; t_ = T[r.choice(len(T), min(4000, len(T)), replace=False)]
    kt = cKDTree(t_); s0, R, t = 1.0, np.eye(3), t_.mean(0) - s_.mean(0)
    for _ in range(15):
        y = s0 * s_ @ R.T + t; d1, i1 = kt.query(y); d2, i2 = cKDTree(y).query(t_)
        k1 = d1 <= np.percentile(d1, 80); k2 = d2 <= np.percentile(d2, 80)
        s0, R, t = umeyama(np.vstack([s_[k1], s_[i2[k2]]]), np.vstack([t_[i1[k1]], t_[k2]]))
    D = np.full(3, s0)
    for _ in range(iters):
        y = (s_ * D) @ R.T + t; d1, i1 = kt.query(y); d2, i2 = cKDTree(y).query(t_)
        k1 = d1 <= np.percentile(d1, 80); k2 = d2 <= np.percentile(d2, 80)
        P = np.vstack([s_[k1], s_[i2[k2]]]); Q = np.vstack([t_[i1[k1]], t_[k2]])
        _, R, _ = umeyama(P * D, Q)
        Pc, Qc = P - P.mean(0), (Q - Q.mean(0)) @ R
        D = np.clip((Pc * Qc).sum(0) / (Pc ** 2).sum(0), (1 - clip) * s0, (1 + clip) * s0)
        t = Q.mean(0) - (P.mean(0) * D) @ R.T
    return lambda X: (X * D) @ R.T + t, D / s0


def surf_dist(A, B):
    return 0.5 * (cKDTree(B).query(A)[0].mean() + cKDTree(A).query(B)[0].mean())


def load_candidate(f):
    """Frame f's SAM 3D mesh placed in the camera (tools/mesh_to_camera.py), simplified, in step 3's object axes."""
    m = trimesh.load(MESH_DIR / f"frame_{f:06d}_camera.glb", force="mesh", process=False)
    V0 = np.asarray(m.vertices, float); C0 = np.asarray(m.visual.vertex_colors, float)[:, :3] / 255
    V, F = fast_simplification.simplify(V0.astype(np.float32), np.asarray(m.faces, np.int32),
                                        target_reduction=max(0.0, 1 - MESH_FACES / len(m.faces)))
    V = V.astype(float); C = C0[cKDTree(V0).query(V)[1]]
    p = STEP3[f]
    return (V - p.t) @ p.M, F.astype(np.int64), C                # camera -> step 3 object axes at frame f


# ------------------------------------------------------------------ per candidate
def frame_small(f):
    return cv2.resize(data.frame_image(seq, f), (Wd, Hd), interpolation=cv2.INTER_AREA)


def gain_psnr(img, real, region):
    """PSNR inside region after fitting real ~ a * img + b per channel (absorbs the light SAM 3D's colours lack)."""
    x = img[region].astype(float); y = real[region].astype(float); res = []
    for c in range(3):
        A = np.c_[x[:, c], np.ones(len(x))]; coef = np.linalg.lstsq(A, y[:, c], rcond=None)[0]
        res.append(y[:, c] - A @ coef)
    mse = np.mean(np.square(res)); raw = np.mean((x - y) ** 2)
    return 10 * np.log10(255 ** 2 / max(mse, 1e-9)), 10 * np.log10(255 ** 2 / max(raw, 1e-9))


_LP = None


def lpips_model():
    """LPIPS (AlexNet), CPU, one thread per worker. Its linear-layer weights ship with the lpips package in the old
    torch format, loaded explicitly (the file comes with the package from PyPI)."""
    global _LP
    if _LP is None:
        import inspect, os, torch, lpips
        torch.set_num_threads(1)
        _LP = lpips.LPIPS(net="alex", pretrained=False, verbose=False).eval()
        w = os.path.join(os.path.dirname(inspect.getfile(lpips.LPIPS)), "weights/v0.1/alex.pth")
        _LP.load_state_dict(torch.load(w, map_location="cpu", weights_only=False), strict=False)
    return _LP


def perceptual(img, real, m):
    """SSIM and LPIPS of img vs real in the box around mask m (+20 px), like the realism's box."""
    import torch
    from skimage.metrics import structural_similarity
    ys, xs = np.where(m)
    y0, y1, x0, x1 = max(0, ys.min() - 20), ys.max() + 20, max(0, xs.min() - 20), xs.max() + 20
    a, b = img[y0:y1, x0:x1], real[y0:y1, x0:x1]
    ssim = structural_similarity(a, b, channel_axis=2, data_range=255)
    t = lambda x: torch.from_numpy(x.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
    with torch.no_grad():
        lp = float(lpips_model()(t(a), t(b)))
    return ssim, lp


def candidate(f):
    t0 = time.time()
    X, F, C = load_candidate(f)
    fit, axis = align(X, S, CLIP); Xa = fit(X)
    if VIDEO_COLOURS:                                            # colours from the even frames only, like step 3
        C, seen = photo_colours({g: replace(STEP3[g], points=Xa, faces=F, rgb=C) for g in SEL}, VIDEO, cam, SEL)
    row = {"frame": f, "scale_l": axis[0], "scale_w": axis[1], "scale_h": axis[2], "surf_dist_m": surf_dist(Xa, S)}
    # selection on the even frames: outline vs SAM 3 mask, colours vs the frame
    ious, pg, pr, ss, lp = [], [], [], [], []
    for g in SEL:
        p = STEP3[g]; pc = Xa @ p.M.T + p.t
        sil = metrics.mesh_silhouette(pc, F, Kd, Wd, Hd)
        sam = cv2.resize(p.mask.astype(np.uint8), (Wd, Hd), interpolation=cv2.INTER_NEAREST) > 0
        ious.append(metrics.compare(sil, sam)[0])
        real = REAL[g]; img = metrics.draw_mesh(real, Kd, pc, F, C)
        region = sil & sam
        if region.sum() > 50:
            a, b = gain_psnr(img, real, region); pg.append(a); pr.append(b)
        s_, l_ = perceptual(img, real, sam); ss.append(s_); lp.append(l_)
    row.update(sel_iou=np.mean(ious), sel_psnr_gain=np.mean(pg), sel_psnr_raw=np.mean(pr),
               sel_ssim=np.mean(ss), sel_lpips=np.mean(lp))
    row.update(judge(Xa, F, C))
    row["seconds"] = time.time() - t0
    rs = np.random.default_rng(f)
    return row, Xa[rs.choice(len(Xa), min(N_SAMPLE, len(Xa)), replace=False)]


def judge(Xa, F, C):
    """[benchmark] the oracle: the benchmark on this surface at step 3's poses, and SSIM / LPIPS on the held-out frames."""
    row = {}
    preds = {g: replace(STEP3[g], points=Xa, faces=F, rgb=C) for g in USABLE}
    df, _ = metrics.per_frame(preds, GT, cam, USABLE)
    s = metrics.summary(df, GT, USABLE); r = metrics.realism(preds, GT, cam, seq, USABLE)
    row.update({"true_" + k: s[k] for k in ("centre err (m)", "rot err (deg)", "L err at true dist (%)",
                                            "W err at true dist (%)", "H err at true dist (%)", "reproj IoU")})
    row["true_realism_db"] = r["realism PSNR (dB)"]
    # [benchmark] perceptual judges on the held-out frames, drawn exactly as the realism does (into the empty scene)
    ss, lp = [], []
    for g in sorted(HELD):
        p = preds[g]; real = frame_small(g)
        gm = GT.mask(g, (cam.height, cam.width)).astype(np.uint8)
        car = cv2.resize(cv2.dilate(gm, np.ones((25, 25), np.uint8)), (Wd, Hd), interpolation=cv2.INTER_NEAREST) > 0
        plate = real.copy(); plate[car] = BG[car]
        img = metrics.draw_mesh(plate, Kd, p.points @ p.M.T + p.t, F, C)
        s_, l_ = perceptual(img, real, cv2.resize(gm, (Wd, Hd)) > 0); ss.append(s_); lp.append(l_)
    row.update(true_ssim=float(np.median(ss)), true_lpips=float(np.median(lp)))
    return row


GT = data.load_ground_truth(seq)
REAL = {g: frame_small(g) for g in SEL}
BG = metrics.empty_background(seq, cam, GT, SCALE)               # [benchmark] cached, as for the realism
VIDEO = data.Frames(data.SEQUENCES / seq / "rgb")

if __name__ == "__main__" and "--step3" in sys.argv:              # [benchmark] the reference: step 3's own surface
    p0 = STEP3[USABLE[0]]
    r = judge(p0.points, p0.faces, p0.rgb); print(r)
    pd.DataFrame([{"what": "pipeline_mesh step 3", **r}]).to_csv(OUT / f"{seq}_step3.csv", index=False)
    sys.exit()

if __name__ == "__main__":
    cands = [f for f in USABLE if (MESH_DIR / f"frame_{f:06d}_camera.glb").exists()]
    if LIMIT:
        cands = cands[:: max(1, len(cands) // LIMIT)][:LIMIT]
    print(f"{seq}: {len(cands)} candidates, {len(SEL)} selection frames, {len(HELD)} held-out, clip {CLIP}", flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 16) as pool:
        res = pool.map(candidate, cands, chunksize=1)
    rows = [r for r, _ in res]; samples = [s for _, s in res]
    # medoid: median distance to the other aligned candidates
    for i, r in enumerate(rows):
        r["medoid_dist_m"] = float(np.median([surf_dist(samples[i], samples[j]) for j in range(len(rows)) if j != i]))
    df = pd.DataFrame(rows).set_index("frame")
    path = OUT / f"{seq}_clip{int(round(CLIP * 100)):02d}{'_video' if VIDEO_COLOURS else ''}{'' if MESH_FACES == 20000 else f'_f{MESH_FACES}'}.csv"
    df.to_csv(path)
    print(f"saved {path.relative_to(data.ROOT)} ({time.time() - t0:.0f} s, {df.seconds.mean():.0f} s per candidate)")
