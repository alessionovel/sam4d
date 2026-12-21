"""Ground truth of the Blender intersection: one row per (frame, car), from scene_spec (the same functions that
animated the cars) and the cameras' camera.json. Also checks the masks and draws the 3D boxes on a few frames.
   python export_gt.py <seq_dir>"""
import sys, os, json, csv, math
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
from scene_spec import FPS, N_FRAMES, CARS, car_pose
seq = sys.argv[1]

def load_cam(p):
    d = json.load(open(p)); K = np.array(d['K']); R = np.array(d['world']['R_world_from_cam_opencv']); t = np.array(d['world']['position_m'])
    return K, R, t

def mask_ids(img):                     # Workbench writes sRGB: car k (linear k*60/255) -> red ~ 132 / 183 / 219
    r = img[..., 2].astype(int); ids = np.zeros(r.shape, np.uint8)
    for k, lo, hi in ((1, 100, 160), (2, 160, 200), (3, 200, 256)): ids[(r >= lo) & (r < hi)] = k
    return ids

def box_corners(x, y, yaw, L, W, H):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = np.array([(sx * L / 2, sy * W / 2, sz * H / 2 + H / 2) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return pts @ Rz.T + np.array([x, y, 0])

for cam_dir in ('', 'camB'):
    K, R, t = load_cam(os.path.join(seq, cam_dir, 'camera.json'))
    rows = []
    for f in range(N_FRAMES):
        ids = mask_ids(cv2.imread(os.path.join(seq, cam_dir, 'masks', f'{f:06d}.png')))
        for car in CARS:
            x, y, yaw = car_pose(car, f / FPS); L, W, H = car['LWH']
            m = ids == car['id']; n = int(m.sum())
            ys, xs = np.nonzero(m)
            bb = (xs.min(), ys.min(), xs.max(), ys.max()) if n else (-1, -1, -1, -1)
            cut = bool(n and (bb[0] == 0 or bb[1] == 0 or bb[2] == m.shape[1] - 1 or bb[3] == m.shape[0] - 1))
            pc = R.T @ (np.array([x, y, H / 2]) - t)                     # box centre in the OpenCV camera frame
            Rc = R.T @ np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
            rows.append(dict(frame=f, sim_time_s=round(f / FPS, 6), car=car['name'], car_id=car['id'], L=L, W=W, H=H,
                             world_x=round(x, 5), world_y=round(y, 5), world_z=round(H / 2, 5), world_yaw_deg=round(math.degrees(yaw), 4),
                             cam_x=round(pc[0], 5), cam_y=round(pc[1], 5), cam_z=round(pc[2], 5),
                             cam_R=';'.join(f'{v:.6f}' for v in Rc.ravel()),
                             mask_px=n, mask_frac=round(n / m.size, 6), mask_x0=bb[0], mask_y0=bb[1], mask_x1=bb[2], mask_y1=bb[3],
                             truncated=int(cut)))
    with open(os.path.join(seq, cam_dir, 'gt.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    vis = {c['name']: sum(1 for r in rows if r['car'] == c['name'] and r['mask_frac'] >= 0.005 and not r['truncated']) for c in CARS}
    print(cam_dir or 'camA', 'frames usable per car (mask >= 0.5 %, not cut):', vis)
    # check image: projected boxes on the masks
    tiles = []
    for f in (40, 100, 160, 220):
        img = cv2.imread(os.path.join(seq, cam_dir, 'masks', f'{f:06d}.png'))
        for car in CARS:
            x, y, yaw = car_pose(car, f / FPS)
            P = (R.T @ (box_corners(x, y, yaw, *car['LWH']) - t).T).T
            if (P[:, 2] < 0.5).any(): continue
            uv = (K @ P.T).T; uv = (uv[:, :2] / uv[:, 2:]).astype(int)
            for i in range(8):
                for j in range(i + 1, 8):
                    if bin(i ^ j).count('1') == 1: cv2.line(img, tuple(uv[i]), tuple(uv[j]), (0, 255, 0), 3)
        tiles.append(cv2.resize(img, (640, 360)))
    cv2.imwrite(os.path.join(seq, cam_dir, 'check_boxes.jpg'), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
