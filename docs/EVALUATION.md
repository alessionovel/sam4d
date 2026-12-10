# Evaluation against ground truth

How well SAM 3 + SAM 3D Objects, and the methods built on top of them, recover a vehicle's position, orientation,
size and appearance in a sequence filmed by a **static, calibrated camera** whose ground truth is known (recordings
from a simulator).

```
sequences/<name>/rgb ──> sam3.ipynb ──> eval_output/sam3_<name>/ ──> sam3d.ipynb ──> eval_output/<name>_sam3d_<camera>/
                                         SAM 3 masks + track IDs      SAM 3D, every frame          one reconstruction per object per frame
                                                                                                              │
sequences/<name>/ (gt.csv, masks/, traj.json) ───────────────────────────────────────────────> benchmark/ <──┘   metrics and tables
```

Methods built on top of SAM 3D read its results and write theirs in the same format, so the benchmark scores them the
same way: `pipeline_points.ipynb` writes `eval_output/<name>_points_known/`, `pipeline_mesh.ipynb` writes
`eval_output/<name>_mesh_known/` and `eval_output/<name>_mesh_nice_known/` (with the triangles of the surface).

**Pipelines never read the ground truth.** `sam3.ipynb`, `sam3d.ipynb`, `pipeline_points.ipynb`, `pipeline_mesh.ipynb` and any method built on them use only
the frames, the SAM 3 output and the camera calibration. The ground truth (`gt.csv`, `masks/`, `traj.json`'s size) is
read only by the benchmark. See [benchmark/README.md](../benchmark/README.md).

## Sequence format

One folder per sequence. Put it (or a link to it) in `sequences/`, which git ignores:

```
sequences/<name>/
├── rgb/          000000.png, 000001.png, ...   frames, named by frame number
├── masks/        000000.png, ...               optional: true object mask (255 = object); a missing file = empty mask
├── camera.json   intrinsics, world pose, ground height
├── gt.csv        one row per frame: the object's pose in the camera frame
└── traj.json     optional: only read for the object size (CARLA's `bbox_extent`)
```

### `camera.json`

```json
{
  "width": 1920, "height": 1080,
  "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
  "world": {                                   // "rh_world" is accepted too
    "position_m": [x, y, z],
    "R_world_from_cam_opencv": [[...], [...], [...]]
  },
  "ground_z": z                                // height of the ground plane in the world (or in traj.json)
}
```

An ideal pinhole camera (no distortion). The world frame must be right-handed with z up. The world pose and `ground_z` are the camera calibration: a pipeline may use them (`CAMERA_MODE = "known"`), they are never derived from the ground truth.

### `gt.csv`

| Column | Required | Meaning |
|---|---|---|
| `frame` | yes | frame number (= file name in `rgb/`) |
| `cam_x`, `cam_y`, `cam_z` | yes | object centre (centre of its 3D box) in the camera frame, metres |
| `cam_qx`, `cam_qy`, `cam_qz`, `cam_qw` | yes | rotation object → camera |
| `sim_time_s`, `visibility`, `truncated`, `mask_frac` | no | simulator information, not used: the frames are chosen from the SAM 3 masks (`benchmark/data.py`, `usable_frames`) |

Conventions:
- **camera frame:** OpenCV, x right, y down, z forward;
- **object frame:** origin at the centre of the object's 3D box, x forward, y left, z up;
- **quaternions:** Hamilton, `(qx, qy, qz, qw)`, mapping object coordinates into camera coordinates: `p_cam = R(q) p_obj + t`.

The object size (length, width, height of the box) is read from `traj.json` (`bbox_extent`, half sizes). Only the benchmark reads it.

## Running it

1. **SAM 3** (`sam3.ipynb`, kernel `.venv-sam3`). In Cell 2:
   ```python
   VIDEO_PATH = "sequences/<name>/rgb"     # a folder of frames works like a video
   FOLDER_FPS = 30                         # the sequence's frame rate
   FPS_TARGET = 3                          # frames per second to process
   PRESET = "high"
   OVERRIDES = {"MAX_WIDTH": 1920}         # keep the native resolution
   OUTPUT_DIR = "./eval_output/sam3_<name>"
   ```
2. **SAM 3D** (`sam3d.ipynb`, kernel `.venv-sam3d`, NVIDIA GPU). In Cell 1: `VIDEO_PATH = "sequences/<name>/rgb"` (the
   same frames), `SAM3_OUTPUT_DIR` = the folder above, `CAMERA_MODE`, and for `"known"`
   `CAMERA_FILE = "sequences/<name>/camera.json"`. Run all cells. It reconstructs every tracked object in every frame whose SAM 3 mask is
   usable (not smaller than `MIN_MASK_AREA` of the image, not touching the border) and writes
   `eval_output/<name>_sam3d_<camera mode>/track_TTT/frame_NNNNNN.npz` plus `run_info.json` (frames used and skipped).
   Interrupted runs resume (`RESUME = True`).
3. **Scoring**: the benchmark (`benchmark/`), see [benchmark/README.md](../benchmark/README.md). `baseline.ipynb` does it for the raw SAM 3D runs (a few minutes on a laptop, no GPU, environment `sam4d`).
4. **Improving**: `pipeline_points.ipynb` (environment `sam4d`, ~10 min with the videos) starts from the `known` runs, builds one model per tracked car and tracks it on the ground, scoring every step against the baseline.
5. **Surface car**: `pipeline_mesh.ipynb` (environment `sam4d`, tens of minutes) starts from the result of `pipeline_points.ipynb` and SAM 3D's meshes (`sam3d.ipynb` with `SAVE_MESH = True`), builds one surface per car and tracks it with its outline.

### Camera given to SAM 3D (`CAMERA_MODE`)

- `"estimate"`: SAM 3D runs as released. MoGe estimates depth and focal length from the image alone, so the object's
  distance and metric size can be far off: a single image cannot tell a small object nearby from a large one far away.
- `"known"`: SAM 3D gets the calibrated camera. The notebook runs MoGe with the true horizontal field of view, scales
  its depth to metres using the ground plane (pixels of the ground around the object, whose depth follows from the
  camera pose and `ground_z`), back-projects it with the true intrinsics and passes that point map to SAM 3D. It uses
  the calibration and the SAM 3 mask only.

Time on an RTX 4090: SAM 3 about 1 s per frame at 1920x1080; SAM 3D about 1 min to load, then ~7 s per frame.
