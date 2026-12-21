# Novel-view test in Blender

A city intersection built by script in Blender, with three cars driving through it, filmed by two cameras at once:

- **camera A**, 11 m above a corner: the input video given to the pipeline;
- **camera B**, 3 m high on the opposite side: a *novel view*, never given to the pipeline.

The pipeline (SAM 3 → SAM 3D with the known camera → `pipeline_points` → `pipeline_mesh`) runs on camera A only. The
reconstructed cars are then put back into the same Blender scene, in place of the real ones, and filmed by both
cameras. This shows the digital twin from a viewpoint it was never fitted to. The exact ground truth (calibration,
poses, boxes and masks of every car in every frame) comes from the scene itself.

Results: the release asset `blender_twin_videos.zip` (videos below), and Appendix IV of the report.

## What is in the scene

| | |
|---|---|
| frames | 240, 30 fps, 8 s, 1920×1080, `out/blender_intersection/rgb/000000.png` … `000239.png` (camera A), `camB/rgb/` (camera B) |
| renderer | EEVEE, 64 samples (Blender 5.0.1). Cycles is in `render.py` too (`ENGINE=CYCLES`), but this Blender build has no denoiser, so it needs ~100 samples and 4× the time |
| road | 4-way intersection, 2 lanes (±1.75 m), 10 m wide roads, raised sidewalks (15 cm), crosswalks, stop lines, street lamps, brick and plaster buildings with windows; textures and sky: CC0, [Poly Haven](https://polyhaven.com) |
| cars | 3 CC-BY models from [Objaverse](https://objaverse.allenai.org) (credits below), scaled to their real length, nose along +x |
| motion | pickup (4.70 m) straight west → east at 10 m/s; police car (5.39 m) from the south, left turn into the westbound lane at 7 m/s; Smart (2.69 m) north → south at 8 m/s, after the others. No collisions |
| ground truth | `camera.json` (both cameras, the format of `tools/calibrate_from_video.py`: world z up, ground at z = 0, OpenCV camera axes), `gt.csv` (per frame and car: box centre and heading in the world, box in the camera, mask statistics), `masks/` (car *k* has red ≈ 132 / 183 / 219 for k = 1, 2, 3, sRGB of k·60/255), `check_boxes.jpg` (the boxes rebuilt from `gt.csv` + `camera.json` over the masks) |

## How to run

From the repository root, with Blender ≥ 4.2 on the PATH and the `sam4d` environment's Python as `$PY`:

```bash
PY=python bash blender/scripts/run_scene.sh
```

It downloads the assets (`scripts/fetch_assets.py`, needs `pip install objaverse`), prepares the cars, builds
`blender/scene.blend`, renders both cameras and their masks, and exports the ground truth into
`blender/out/blender_intersection/` (about 15 min on an RTX 4090). Then the pipeline on camera A:

- `sam3.ipynb`: `VIDEO_PATH = "blender/out/blender_intersection/rgb"`, `FPS_TARGET = 15`, `PRESET = "high"`,
  `OVERRIDES = {"MAX_WIDTH": 1920}`, `OUTPUT_DIR = "./eval_output/sam3_blender_intersection"` (3 tracks, one per car);
- `sam3d.ipynb`: the same `VIDEO_PATH`, that `SAM3_OUTPUT_DIR`, `CAMERA_FILE = "blender/out/blender_intersection/camera.json"`,
  `CAMERA_MODE = "known"`, `SAVE_MESH = True`, `FRAME_NUMBERS = list(range(0, 240, 4))`;
- link the meshes where `pipeline_mesh.ipynb` reads them: `ln -s ../blender_intersection_sam3d_known eval_output/meshes/`;
- `pipeline_points.ipynb` and `pipeline_mesh.ipynb` with `RUNS = ["blender_intersection_sam3d_known"]` (for
  `pipeline_mesh`, one process per car with `TRACKS = [0]`, `[1]`, `[2]` is 3× faster).

Then the twin, put back into the scene and filmed by both cameras:

```bash
PY=python bash blender/scripts/run_twin.sh blender_intersection_mesh_nice_known step4
```

writes `blender/out/twin_step4_A_B.mp4` (top: camera A, bottom: camera B; left: real cars, right: twin) and prints
the lean of each car, the height of its lowest point and its centre error. `scripts/export_twin.py --level` sets each
car level on its wheels first (see below); `scripts/score_world.py <result> blender/out/blender_intersection` gives
centre, heading and length errors per car for any result.

## Results (median over the reconstructed frames; police car / Smart / pickup)

| | Centre (m) | Heading (°) | Length (m), true 5.39 / 2.69 / 4.70 | Lean (°) |
|---|---|---|---|---|
| SAM 3D per frame (known) | 0.22 / 0.15 / 0.14 | 1.4 / 2.6 / 1.2 | 5.33 / 3.03 / 4.15 | – |
| `pipeline_points` | 0.15 / 0.07 / 0.10 | 3.5 / 7.0 / 10.9 | 4.76 / 2.51 / 3.63 | – |
| `pipeline_mesh` step 3 | 0.08 / 0.09 / 0.08 | 2.4 / 5.5 / 6.6 | 5.26 / 2.48 / 3.72 | 14.8 / 11.1 / 6.6 |
| `pipeline_mesh` step 4 | 0.09 / 0.10 / 0.11 | 2.1 / 4.2 / 7.6 | 5.05 / 2.51 / 3.76 | 16.1 / 9.9 / 6.5 |
| step 4, levelled on its wheels | 0.13 / 0.15 / 0.11 | – | – | 0.8 / 0.9 / 1.2 |

Reconstructed frames: 15 / 22 / 22. A car exists in the twin only between its first and last fully visible frame in
camera A (police car 52–120, pickup 104–188, Smart 128–212), so it appears late and disappears early.

**The lean.** The fused shapes lean 6–16° inside their own axes, while their poses are exactly upright. The lean comes
from SAM 3D's object axes, seen from one height only, and the outline that the tracking fits from 11 m above barely
depends on it: invisible from camera A, obvious from camera B. Setting each shape level on its four tyre contacts
(the lowest points of the four quarters of its footprint; a small rotation about the centre of its box) removes it, at
the cost of 1–5 cm in position. It is applied here when the cars are put back into the scene (`--level`); in
`pipeline_mesh.ipynb` the same levelling is an option, `LEVEL`, off until it is checked on the CARLA sequences.

## Scripts (`scripts/`)

| | |
|---|---|
| `scene_spec.py` | everything that defines the motion and the cameras (used by the scene and by the ground truth) |
| `fetch_assets.py`, `prep_car.py`, `inspect_car.py`, `check_car.py` | assets: download, normalise a car (nose +x, real length, wheels on z = 0; `pca` aligns a scan that is not axis-aligned), check by eye |
| `build_scene.py`, `render.py`, `preview.py` | the scene, the final renders (RGB and masks), quick previews |
| `export_cameras.py`, `export_gt.py` | ground truth |
| `export_twin.py`, `build_twin.py`, `compose.py`, `check_twin.py`, `score_world.py` | the twin back in the scene, the comparison video, the checks |
| `run_scene.sh`, `run_twin.sh` | the whole chain |

Two traps met while building it: objects imported from glTF are in quaternion rotation mode, so setting
`rotation_euler` does nothing (`build_scene.py` switches the cars to Euler); and overlapping boxes with coincident
walls render black in Cycles (the building rows do not overlap).

## Credits and licences

- Cars (CC-BY 4.0, from Sketchfab via Objaverse): ["Toyota Pickup truck"](https://sketchfab.com/3d-models/cad83751a295463bbb8b823c11a181ea)
  by alban; ["2001 Crown Victoria Police Interceptor Game Prop"](https://sketchfab.com/3d-models/9f30d360cee343efb5a441978ddb57bd)
  by haoliu95; ["Smart ForTwo w451 Low poly model"](https://sketchfab.com/3d-models/25c6874d173a4f6ca63e150bbd505686)
  by DanielZhabotinsky. Rescaled and re-oriented; shown in the renders.
- Textures (`asphalt_02`, `large_grey_tiles`, `red_brick_03`, `painted_plaster_wall`, `beige_wall_001`,
  `concrete_wall_003`, `plastered_wall`) and sky (`kloofendal_48d_partly_cloudy_puresky`): CC0, Poly Haven.
- The downloaded assets are not versioned; `fetch_assets.py` gets them again.
