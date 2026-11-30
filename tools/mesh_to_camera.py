"""Write a camera-frame copy (frame_NNNNNN_camera.glb) of every mesh saved by sam3d.ipynb with SAVE_MESH = True.

SAM 3D's .glb is in its normalised object space, rotated z-up -> y-up by its exporter (to_glb). This undoes that
rotation (back to the space of `xyz_local` in the .npz) and applies the frame's pose from the .npz, giving the mesh in
the OpenCV camera frame (x right, y down, z forward), in metres:

    p_obj = (gx, -gz, gy)                     # undo the exporter's y-up rotation
    p_p3d = (scale * p_obj) @ R(q) + t        # SAM 3D pose, PyTorch3D camera (x left, y up, z forward)
    p_cv  = diag(-1, -1, 1) p_p3d

Usage (environment .venv-sam3d, or any Python with numpy and trimesh):
    python tools/mesh_to_camera.py eval_output/meshes/lap_03_turntable_sam3d_known [...]
"""
import sys
from pathlib import Path

import numpy as np
import trimesh


def quat_to_R(w, x, y, z):           # same as pytorch3d.transforms.quaternion_to_matrix
    n = 2 / (w * w + x * x + y * y + z * z)
    return np.array([[1 - n * (y * y + z * z), n * (x * y - z * w), n * (x * z + y * w)],
                     [n * (x * y + z * w), 1 - n * (x * x + z * z), n * (y * z - x * w)],
                     [n * (x * z - y * w), n * (y * z + x * w), 1 - n * (x * x + y * y)]])


def pose_mesh(glb, npz, out):
    m = trimesh.load(glb, force="mesh", process=False)
    d = np.load(npz)
    g = np.asarray(m.vertices, float)
    p_obj = np.c_[g[:, 0], -g[:, 2], g[:, 1]]
    p = (float(d["scale"][0]) * p_obj) @ quat_to_R(*d["quat_wxyz"]) + d["translation"]
    p[:, :2] *= -1
    m.vertices = p                    # all three maps are proper rotations: face winding is kept
    m.export(out)


for run in map(Path, sys.argv[1:]):
    n = 0
    for glb in sorted(run.glob("track_*/frame_*[0-9].glb")):
        out = glb.with_name(glb.stem + "_camera.glb")
        if not out.exists():
            pose_mesh(glb, glb.with_suffix(".npz"), out)
            n += 1
    print(f"{run}: {n} meshes written in the camera frame")
