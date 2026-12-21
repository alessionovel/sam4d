"""[benchmark] Appearance of every method with three judges, on the held-out frames of the realism protocol.

For each simulated sequence and each result folder (SAM 3D per frame with both cameras, pipeline_points,
pipeline_mesh step 3 and step 4), every held-out frame (data.heldout_frames of the run's usable frames) is drawn as
metrics.realism does: the reconstruction into the real frame with the car replaced by the empty background, at 1/2
resolution. Compared with the real frame in a box around the true mask (+20 px):
  - PSNR (dB, higher is better): the benchmark's realism, recomputed as a check;
  - SSIM (higher is better): structural similarity of the box;
  - LPIPS (AlexNet, lower is better): learned perceptual distance of the box.
Medians over the frames. Environment sam4d plus PyTorch (CPU) and lpips.
Writes eval_output/benchmark_results/appearance_tables.csv. Usage: python tools/appearance_scores.py [--procs N]
"""
import inspect, os, sys
import multiprocessing as mp
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import data, metrics

SEQS = ["lap_01_slalom", "lap_03_turntable", "lap_04_model3_turntable"]
METHODS = {"SAM 3D, estimate": "{s}_sam3d_estimate", "SAM 3D, known": "{s}_sam3d_known",
           "pipeline_points": "{s}_points_known", "pipeline_mesh step 3": "{s}_mesh_known",
           "pipeline_mesh step 4": "{s}_mesh_nice_known"}
SCALE = 2
_LP = None


def lpips_model():
    global _LP
    if _LP is None:
        import torch, lpips
        torch.set_num_threads(1)
        _LP = lpips.LPIPS(net="alex", pretrained=False, verbose=False).eval()
        w = os.path.join(os.path.dirname(inspect.getfile(lpips.LPIPS)), "weights/v0.1/alex.pth")
        _LP.load_state_dict(torch.load(w, map_location="cpu", weights_only=False), strict=False)   # file of the lpips package
    return _LP


def score(job):
    import torch
    from skimage.metrics import structural_similarity
    seq, method, folder = job
    cam = data.load_camera(seq); gt = data.load_ground_truth(seq)
    usable = __import__("json").load(open(data.EVAL_OUTPUT / f"{seq}_sam3d_known" / "run_info.json"))["tracks"]["0"]["frames"]
    preds = metrics.load_reconstructions(data.EVAL_OUTPUT / folder / "track_000")
    bg = metrics.empty_background(seq, cam, gt, SCALE)
    K = cam.K.copy(); K[:2] /= SCALE; H, W = bg.shape[:2]
    t = lambda x: torch.from_numpy(x.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
    rows = []
    for f in data.heldout_frames(usable):
        if f not in preds:
            continue
        p = preds[f]; pts = p.points @ p.M.T + p.t
        real = cv2.resize(data.frame_image(seq, f), (W, H), interpolation=cv2.INTER_AREA)
        gm = gt.mask(f, (cam.height, cam.width)).astype(np.uint8)
        car = cv2.resize(cv2.dilate(gm, np.ones((25, 25), np.uint8)), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        plate = real.copy(); plate[car] = bg[car]
        img = metrics.draw(plate, K, pts, p)
        ys, xs = np.where(cv2.resize(gm, (W, H)) > 0)
        y0, y1, x0, x1 = max(0, ys.min() - 20), ys.max() + 20, max(0, xs.min() - 20), xs.max() + 20
        a, b = img[y0:y1, x0:x1], real[y0:y1, x0:x1]
        d = a.astype(float) - b
        with torch.no_grad():
            lp = float(lpips_model()(t(a), t(b)))
        rows.append((10 * np.log10(255 ** 2 / max(np.mean(d ** 2), 1e-9)),
                     structural_similarity(a, b, channel_axis=2, data_range=255), lp))
    r = np.array(rows)
    return {"sequence": seq, "method": method, "held-out frames": len(r), "PSNR (dB)": float(np.median(r[:, 0])),
            "SSIM": float(np.median(r[:, 1])), "LPIPS": float(np.median(r[:, 2]))}


if __name__ == "__main__":
    jobs = [(s, m, f.format(s=s)) for s in SEQS for m, f in METHODS.items() if (data.EVAL_OUTPUT / f.format(s=s)).exists()]
    n = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 15
    with mp.get_context("fork").Pool(n) as pool:
        res = pool.map(score, jobs, chunksize=1)
    df = pd.DataFrame(res).set_index(["sequence", "method"])
    out = data.EVAL_OUTPUT / "benchmark_results" / "appearance_tables.csv"
    df.to_csv(out); print(df.round(3).to_string()); print("saved:", out.relative_to(data.ROOT))
