"""Exports a sam4d result (e.g. pipeline_mesh step 4, eval_output/<seq>_mesh_nice_known) for Blender: one PLY per car
(the reconstructed surface with its own vertex colours, in the car's own axes) and its world pose in every video frame.
The pose comes from the result's camera-frame poses and the run's camera.json (world = Blender's world): reconstructed
frames as they are, the frames in between interpolated as in sam4d/tools/twin_video.py (position linearly, rotation
along the shortest arc), only between a car's first and last reconstructed frame.
With --level, each car is first set level on its wheels: the lowest point of each quarter of its footprint (front-left,
front-right, rear-left, rear-right) is taken as a tyre contact, the plane through the four is made horizontal by a small
rotation about the footprint centre, and the car is set down so that this plane lies on the road (z = 0) in every frame.
The poses stay those of the result (they are already upright: only the shape leans, from SAM 3D's own object axes).
   python export_twin.py <result folder name in sam4d/eval_output> <out_dir> [--level]      (environment sam4d)"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

SAM4D = Path(__file__).resolve().parents[2]          # the repository root
sys.path.insert(0, str(SAM4D))
from benchmark import data, metrics
from pipeline import repo_path

result, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
LEVEL = '--level' in sys.argv
info = json.load(open(data.EVAL_OUTPUT / result / 'run_info.json'))
cam = json.load(open(repo_path(info['camera_file'])))
Rw = np.array(cam['world']['R_world_from_cam_opencv']); tw = np.array(cam['world']['position_m'])


def write_ply(path, V, F, C):
    C = (np.clip(C, 0, 1) * 255).astype(np.uint8)
    with open(path, 'wb') as fh:
        fh.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\n'
                  f'property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n'
                  f'element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n').encode())
        v = np.zeros(len(V), dtype=[('p', '<f4', 3), ('c', 'u1', 3)]); v['p'] = V; v['c'] = C; fh.write(v.tobytes())
        f = np.zeros(len(F), dtype=[('n', 'u1'), ('i', '<i4', 3)]); f['n'] = 3; f['i'] = F; fh.write(f.tobytes())


def contacts(V):
    """Tyre contacts: the mean of the lowest 1 % of the points in each quarter of the footprint (car axes, z up)."""
    c = (np.percentile(V[:, :2], 2, 0) + np.percentile(V[:, :2], 98, 0)) / 2; q = V[:, :2] - c; out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            s = (np.sign(q[:, 0]) == sx) & (np.sign(q[:, 1]) == sy); z = V[s, 2]
            out.append(V[s][z <= np.percentile(z, 1)].mean(0))
    return np.array(out)


def level(V, iterations=4):
    """Small rotation about the centre of the car's 1-99 % box (where the tracking put the car) that makes the plane of
    the four tyre contacts horizontal (repeated: the contacts move a little with each rotation), and the height of
    that plane afterwards. Car axes: z up (the result's poses are upright)."""
    o = (np.percentile(V, 1, 0) + np.percentile(V, 99, 0)) / 2; total = np.eye(3)
    for _ in range(iterations):
        P = contacts(V)
        a, b, _ = np.linalg.lstsq(np.c_[P[:, :2], np.ones(4)], P[:, 2], rcond=None)[0]
        n = np.array([-a, -b, 1.0]); n /= np.linalg.norm(n)
        R = Rotation.align_vectors([[0, 0, 1]], [n])[0].as_matrix()
        V = (V - o) @ R.T + o; total = R @ total
    return V, float(contacts(V)[:, 2].mean()), float(np.degrees(np.arccos(np.clip(total[2, 2], -1, 1))))


cars = {}
for d in sorted((data.EVAL_OUTPUT / result).glob('track_*')):
    preds = metrics.load_reconstructions(d)
    keys = np.array(sorted(preds)); p0 = preds[keys[0]]
    slerp = Slerp(keys, Rotation.from_matrix([preds[k].M for k in keys])) if len(keys) > 1 else None
    T = np.array([preds[k].t for k in keys])
    V = p0.points; ground = None
    if LEVEL:
        V, ground, tilt = level(V)
        print(f'{d.name}: levelled by {tilt:.1f} deg')
    frames = {}
    for f in range(int(keys[0]), int(keys[-1]) + 1):
        M = slerp([f]).as_matrix()[0] if slerp else p0.M                 # object axes -> OpenCV camera
        t = np.array([np.interp(f, keys, T[:, i]) for i in range(3)])
        A = np.eye(4); A[:3, :3] = Rw @ M; A[:3, 3] = Rw @ t + tw         # object axes -> world
        if LEVEL:
            A[2, 3] = -ground                                              # tyre-contact plane on the road (z = 0)
        frames[f] = A.tolist()
    name = d.name
    write_ply(out / f'{name}.ply', V, p0.faces, p0.rgb)
    cars[name] = dict(ply=f'{name}.ply', reconstructed=keys.tolist(), frames=frames)
    print(name, len(p0.points), 'vertices', len(p0.faces), 'faces, frames', keys[0], '-', keys[-1], f'({len(keys)} reconstructed)')
json.dump(dict(result=result, cars=cars), open(out / 'twin.json', 'w'))
