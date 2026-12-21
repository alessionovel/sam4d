"""Position, heading and size of a sam4d result vs the Blender ground truth, per car (world frame, metres/degrees).
   python score_world.py <result name in sam4d/eval_output> <seq dir>        (environment sam4d)"""
import sys, json, math
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))          # the repository root
from benchmark import data, metrics
from pipeline import repo_path
res, seq = sys.argv[1], Path(sys.argv[2])
gt = pd.read_csv(seq / 'gt.csv'); cam = json.load(open(seq / 'camera.json'))
Rw = np.array(cam['world']['R_world_from_cam_opencv']); tw = np.array(cam['world']['position_m'])
rows = []
for d in sorted((data.EVAL_OUTPUT / res).glob('track_*')):
    P = metrics.load_reconstructions(d)
    for f, p in P.items():
        V = p.points @ (Rw @ p.M).T + (Rw @ p.t + tw)                 # world points of the surface / point cloud
        g = gt[gt.frame == f]
        c = (np.percentile(V, 1, 0) + np.percentile(V, 99, 0)) / 2  # centre of the 1-99 % box (as the benchmark)
        k = np.argmin(np.hypot(g.world_x - c[0], g.world_y - c[1])); r = g.iloc[k]
        lo, hi = np.percentile(p.points, 1, 0), np.percentile(p.points, 99, 0); ext = hi - lo
        xy = V[:, :2] - V[:, :2].mean(0); ev = np.linalg.eigh(np.cov(xy.T))[1][:, -1]     # main horizontal axis
        yaw = math.degrees(math.atan2(ev[1], ev[0])); dyaw = (yaw - r.world_yaw_deg + 90) % 180 - 90   # up to front/back
        rows.append(dict(track=d.name, car=r.car, frame=f, centre_err_m=float(np.hypot(c[0] - r.world_x, c[1] - r.world_y)),
                         height_err_m=float(c[2] - r.world_z), heading_err_deg=abs(dyaw), length_m=float(max(ext[:2])), true_L=r.L))
df = pd.DataFrame(rows)
print(df.groupby(['track', 'car']).agg(frames=('frame', 'size'), centre_m=('centre_err_m', 'median'), centre_max=('centre_err_m', 'max'),
      heading_deg=('heading_err_deg', 'median'), length=('length_m', 'median'), true_L=('true_L', 'first')).round(3).to_string())
