"""Digital-twin video: the original video on top, the reconstruction below, frame by frame.

The reconstruction is a result in the sam3d.ipynb format with triangles, all its tracks (default for a sequence:
pipeline_mesh step 4, eval_output/<sequence>_mesh_nice_known/: one SAM 3D mesh per car with its own colours, on the
poses of step 3), drawn with the camera of the run into the scene without the cars, at 1/2 resolution. Background:
the benchmark's empty scene for a simulated sequence, or an image given with --bg (e.g. the median of the frames).
The pipeline reconstructs one frame in a few; the frames in between get a pose interpolated from the two nearest ones
of the same car (position linearly, rotation along the shortest arc); a car is drawn only between its first and last
reconstructed frame, and the shape of each car is the same in every frame. Nearer cars are drawn over farther ones.

Usage: python tools/twin_video.py <result folder in eval_output> [--bg image] [--fps 25] [--out name.mp4] [--nolabel]
       python tools/twin_video.py <sequence>            (simulated sequences: <sequence>_mesh_nice_known)
Writes eval_output/videos/twin_<name>.mp4. Environment sam4d.
"""
import json, os, sys
import multiprocessing as mp
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import data, metrics, video
from pipeline import repo_path

arg = sys.argv[1]
opt = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
result = arg if (data.EVAL_OUTPUT / arg).is_dir() else f"{arg}_mesh_nice_known"
info = json.load(open(data.EVAL_OUTPUT / result / "run_info.json"))
cam = data.load_camera_file(repo_path(info["camera_file"]))
FR = data.Frames(repo_path(info["video_path"]))
vp = Path(info["video_path"]); seq = vp.parent.name if vp.name == "rgb" else vp.stem
FPS = float(opt("--fps", 30 if vp.name == "rgb" else 25))
SCALE = 2
K = cam.K.copy(); K[:2] /= SCALE; W, H = cam.width // SCALE, cam.height // SCALE
bg_path = opt("--bg") or data.EVAL_OUTPUT / "benchmark_cache" / f"{seq}_background_{W}.png"
BG = cv2.resize(cv2.imread(str(bg_path)), (W, H), interpolation=cv2.INTER_AREA)[..., ::-1].copy()

CARS = []                                          # per track: surface, colours, pose interpolators, frame range
for d in sorted((data.EVAL_OUTPUT / result).glob("track_*")):
    preds = metrics.load_reconstructions(d)
    keys = np.array(sorted(preds)); p0 = preds[keys[0]]
    CARS.append({"track": int(d.name.split("_")[1]), "V": p0.points, "F": p0.faces, "C": p0.rgb, "keys": keys,
                 "slerp": Slerp(keys, Rotation.from_matrix([preds[k].M for k in keys])) if len(keys) > 1 else None,
                 "T": np.array([preds[k].t for k in keys]), "M0": p0.M})
F0 = min(c["keys"][0] for c in CARS); F1 = max(c["keys"][-1] for c in CARS)
FRAMES = [f for f in range(F0, F1 + 1) if f in FR]


def pose(c, f):
    M = c["slerp"]([f]).as_matrix()[0] if c["slerp"] else c["M0"]
    return M, np.array([np.interp(f, c["keys"], c["T"][:, i]) for i in range(3)])


NOLABEL = "--nolabel" in sys.argv                 # clean frames (for figures)


def label(img, text):
    if NOLABEL:
        return img
    for col, w in (((0, 0, 0), 4), ((255, 255, 255), 2)):
        cv2.putText(img, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, w, cv2.LINE_AA)
    return img


_FR = {}


def frames():
    """The video reader of this process: a video file's decoder does not survive fork(), so each worker opens its own."""
    if os.getpid() not in _FR:
        _FR[os.getpid()] = data.Frames(repo_path(info["video_path"]))
    return _FR[os.getpid()]


def render(f):
    real = cv2.resize(frames().image(f), (W, H), interpolation=cv2.INTER_AREA)
    twin = BG.copy(); shown = []
    for c in CARS:
        if c["keys"][0] <= f <= c["keys"][-1]:
            M, t = pose(c, f); shown.append((t[2], c, M, t))
    for _, c, M, t in sorted(shown, key=lambda s: -s[0]):          # far first
        twin = metrics.draw_mesh(twin, K, c["V"] @ M.T + t, c["F"], c["C"])
    n_rec = sum(f in set(c["keys"].tolist()) for _, c, _, _ in shown)
    return np.vstack([label(real.copy(), f"original  frame {f}"),
                      label(twin, f"digital twin: {len(shown)} SAM 3D cars ({n_rec} reconstructed here, rest interpolated)")])


if __name__ == "__main__":
    print(f"{result}: {len(CARS)} cars, frames {F0}-{F1}, {len(FRAMES)} frames at {FPS:g} fps", flush=True)
    with mp.get_context("fork").Pool(18) as pool:
        imgs = pool.map(render, FRAMES, chunksize=4)
    out = video.VIDEOS / (opt("--out") or f"twin_{seq}.mp4")
    print("saved:", video.write_mp4(imgs, out, fps=FPS).relative_to(data.ROOT))
