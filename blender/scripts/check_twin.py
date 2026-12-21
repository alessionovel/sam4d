"""Tilt of the underside, height of the lowest point and centre error vs ground truth, for exported twins.
   python check_twin.py <twin dir> [...]"""
import json, sys, numpy as np, pandas as pd
gt = pd.read_csv('out/blender_intersection/gt.csv')
def ply(p):
    with open(p, 'rb') as f:
        h = b''
        while not h.endswith(b'end_header\n'): h += f.readline()
        n = int([l for l in h.split(b'\n') if l.startswith(b'element vertex')][0].split()[-1])
        return np.frombuffer(f.read(n * 15), dtype=[('p', '<f4', 3), ('c', 'u1', 3)])['p'].astype(float)
def slope(P, a):
    q = P[:, a]; lo, hi = np.percentile(q, [10, 90]); bins = np.linspace(lo, hi, 9); xs, zs = [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        s = (q >= b0) & (q < b1)
        if s.sum() > 20: xs.append((b0 + b1) / 2); zs.append(np.percentile(P[s, 2], 3))
    return np.degrees(np.arctan(np.polyfit(xs, zs, 1)[0]))
for k in sys.argv[1:]:
    d = json.load(open(f'{k}/twin.json'))
    for name, c in d['cars'].items():
        P = ply(f'{k}/{c["ply"]}'); zlow, err = [], []
        for f in c['reconstructed']:
            A = np.array(c['frames'][str(f)]); W = P @ A[:3, :3].T + A[:3, 3]
            zlow.append(np.percentile(W[:, 2], 0.5))
            ctr = (np.percentile(W, 1, 0) + np.percentile(W, 99, 0)) / 2; g = gt[gt.frame == f]
            err.append(np.min(np.hypot(g.world_x - ctr[0], g.world_y - ctr[1])))
        print(f'{k.split("/")[-1]:18s} {name}: slope across {slope(P,0):5.1f} along {slope(P,1):5.1f} deg | lowest {np.median(zlow):+.2f} m | centre err {np.median(err):.3f} m')
