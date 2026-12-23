# sam4d

Text-prompted vehicle tracking in video with **SAM 3**, followed by 3D reconstruction of each tracked vehicle in every frame with **SAM 3D Objects**.

```
video ──> sam3.ipynb ────────> sam3d.ipynb ──────────> pipeline_points.ipynb ──> pipeline_mesh.ipynb ──> benchmark/
          (track "car")        (3D per tracked car,    (one consistent model     (the same car as one      (scores any result on
          masks + track IDs    per frame)              per car, smooth motion)   surface, from SAM 3D's    simulated sequences)
                                                                                  meshes)
```

On simulated sequences with known ground truth, the benchmark (`benchmark/`) measures position, orientation, size, consistency over time and appearance: see [docs/EVALUATION.md](docs/EVALUATION.md).

**Report:** the method, the experiments and all the results are written up in [report/neurips_2026.pdf](report/neurips_2026.pdf) (sources in [report/](report/)).

## Results at a glance

Each GIF shows three panels side by side, all from the same camera:

- **Original video**: the input.
- **Step 3: fused surface**: `pipeline_mesh.ipynb`'s main result, one closed surface per vehicle voted from all frames,
  with its proportions fitted to the SAM 3 masks and colours taken from the video. It is the most accurate version and
  the one scored in the tables, but its details and colours are blurred.
- **Step 4: one SAM 3D mesh**: the display version, one of SAM 3D's own per-frame meshes with its own colours, placed on
  exactly the same poses as step 3. It looks sharper, but keeps that frame's proportions.

The reconstructions are drawn into the scene without the vehicles (`tools/twin_video.py`; GIFs made with
`tools/make_readme_gifs.py`).

**Real traffic video**, camera estimated from the video itself: 5 s, four vehicles (SAM 3 tracks 6, 7, 8, 10).

![Real traffic video: original, step 3 fused surfaces and step 4 SAM 3D meshes side by side](docs/media/twin_input_video.gif)

**Kraken slalom** (simulated, CARLA): the Formula Student car driving through the cones.

![Kraken slalom: original, step 3 fused surface and step 4 SAM 3D mesh side by side](docs/media/twin_lap_01_slalom.gif)

**Tesla Model 3 turntable** (simulated, CARLA): one full turn, 3x speed.

![Model 3 turntable: original, step 3 fused surface and step 4 SAM 3D mesh side by side](docs/media/twin_lap_04_model3_turntable.gif)

**Kraken turntable** (simulated, CARLA): one full turn, 3x speed.

![Kraken turntable: original, step 3 fused surface and step 4 SAM 3D mesh side by side](docs/media/twin_lap_03_turntable.gif)

Between reconstructed frames (one in ten on the simulated sequences, about one in two on the real video) the poses are
interpolated. On the real video a vehicle appears only while its SAM 3 mask is large enough and not cut by the border.
The step-4 videos are in `twin_videos.zip` of the [latest release](https://github.com/alessionovel/sam4d/releases/latest);
the step-3 ones are made with `tools/twin_video.py <sequence>_mesh_known`.

**Novel view** (simulated, Blender): a city intersection filmed by two cameras at once. The pipeline sees only camera
A (left); the reconstructed cars (step 4, set level on their wheels) are put back into the same scene and filmed by
camera B, which the pipeline never saw (right: real cars, then the twin). Details and numbers:
[blender/README.md](blender/README.md).

![Blender intersection: input camera, novel camera with the real cars and with the digital twin](docs/media/twin_blender_novel_view.gif)

## Repository layout

```
.
├── sam3.ipynb             # Step 1: segment and track every object matching a text prompt
├── sam3d.ipynb            # Step 2: SAM 3D on every frame, for every SAM 3 track (never reads the ground truth)
├── benchmark/             # Data, metrics and rules to score any method against the ground truth
├── tools/
│   ├── mesh_to_camera.py      # SAM 3D's meshes placed in the camera
│   ├── mesh_clip.py           # preview video of the per-frame meshes
│   ├── calibrate_from_video.py# approximate camera calibration of a real video (no ground truth, no target)
│   ├── twin_video.py          # digital-twin video: original on top, reconstruction below
│   ├── make_readme_gifs.py    # README GIFs: original | step 3 | step 4 side by side
│   ├── appearance_scores.py   # [benchmark] PSNR, SSIM and LPIPS of every method on the held-out frames
│   └── mesh_choice*.py        # experiment: how step 4 of pipeline_mesh should choose its single mesh
├── environment.yml        # Laptop environment "sam4d" for the benchmark and the analysis notebooks (no GPU)
├── baseline.ipynb         # Scores the raw SAM 3 + SAM 3D results with the benchmark (the reference numbers)
├── pipeline_points.ipynb  # Step 3: one consistent model per car, tracked on the ground, scored step by step
├── pipeline_mesh.ipynb    # Step 4: the same car as one surface built from SAM 3D's meshes, tracked with its outline
├── pipeline.py            # Code shared by the pipeline notebooks (inputs, ground tracker, smoothing, colours, saving, scoring)
├── sam-3d-objects/        # git submodule: Meta's SAM 3D Objects code, pinned (see below)
├── blender/               # Novel-view test: a Blender intersection, the twin put back into it (blender/README.md)
├── report/                # Course report (NeurIPS template): sources, figures and the compiled PDF (report/neurips_2026.pdf)
├── docs/
│   ├── SETUP.md           # Environment setup (sam3, sam3d, benchmark)
│   ├── RELEASING.md       # How submodule updates and data releases are managed
│   ├── EVALUATION.md      # Ground-truth sequence format, how to produce results to score
│   └── TROUBLESHOOTING.md # Known problems, causes and fixes
├── .gitmodules
└── .gitignore             # Excludes outputs, videos, environments and downloaded release files
```

Not tracked (downloaded or generated locally): `input_video.mp4`, `sam3_output/`, `sequences/`, `eval_output/`, `release/` (downloaded release assets), `sam-3d-objects/checkpoints/hf`.

## What is versioned where

| What | Where | How |
|---|---|---|
| Notebooks and docs | this repository | normal commits on `main` |
| SAM 3D Objects code | `sam-3d-objects/` | git submodule pinned to `f91db41` (facebookresearch/sam-3d-objects), the version the notebooks were tested with |
| Model weights | Hugging Face (gated) | downloaded locally, never committed (see [docs/SETUP.md](docs/SETUP.md)) |
| Input video + the notebooks' outputs | GitHub Releases | one release per experiment, tagged on the commit that produced it |

The release workflow and how to update the submodule are described in [docs/RELEASING.md](docs/RELEASING.md).

## How it works

### 1. `sam3.ipynb`: tracking (Hugging Face Transformers `Sam3VideoModel`)
- Loads the video (or a folder of numbered frames) at about `FPS_TARGET` frames per second, resized according to a memory preset (`low` / `medium` / `high`, chosen automatically from the available VRAM).
- Segments and tracks every object matching `PROMPTS` (default `["car"]`) through the whole clip.
- Writes `sam3_output/`:
  - `tracked_output.mp4`: overlay video
  - `tracks.csv`: one row per object per frame, with box, score, frame and mask paths
  - `frames/`, `masks/`: the raw frames and one binary mask per object per frame
  - `run_info.json`: mapping back to the original video

### 2. `sam3d.ipynb`: 3D reconstruction (Meta SAM 3D Objects)
- Input: the same frames given to `sam3.ipynb` (`VIDEO_PATH`: a video file or a folder of numbered frames, at their original resolution), the `sam3.ipynb` output and, for `CAMERA_MODE = "known"`, the camera calibration (`CAMERA_FILE`).
- Reconstructs every SAM 3 track (`TRACKS`) in every frame (`FRAMES`) whose SAM 3 mask is usable (large enough, not touching the border), each frame on its own from one image and one mask; hidden sides are inferred by the model. It never reads the ground truth.
- `CAMERA_MODE`: `"estimate"` (SAM 3D as released) or `"known"` (calibrated camera + ground plane, simulated sequences).
- Writes `eval_output/<name>_sam3d_<camera mode>/track_TTT/frame_NNNNNN.npz` (name: the sequence folder or the video): the pose, the centres of up to 20 000 Gaussians with opacity above 0.5 as points (`MAX_POINTS`), their colours and the mask. With `SAVE_PLY` it also saves the full Gaussian splat (position, size, rotation, opacity and colour of every Gaussian, ~5-10 MB per frame), with `SAVE_MESH` the mesh (in SAM 3D's object space with y up; `tools/mesh_to_camera.py` places it in the camera). Plus `run_info.json` (frames used and skipped). Interrupted runs resume.

### 3. `pipeline_points.ipynb`: one consistent car (needs `CAMERA_MODE = "known"`)
- Starts from the `sam3d.ipynb` results and fixes one problem per step, each scored with the benchmark: (1) front/back label swaps, (2) one model for the whole video (vote average of all frames vs the medoid frame), (3) tracking that model on the ground plane by fitting the SAM 3 masks (position and heading per frame, one scale per video), (4) smoothing the trajectory, (5) colours from the video frames. It also lists what was tried and left out.
- Uses only the frames, the SAM 3 masks, the SAM 3D results and the calibration (never the ground truth, never the frame rate). Every SAM 3 track gets its own model.
- Also runs on videos without ground truth (a real video), as long as the camera is calibrated (`camera.json` and a `sam3d.ipynb` run with `CAMERA_MODE = "known"`): every run is processed and saved, and only sequences with a ground truth are scored. `baseline.ipynb` lists the others without scoring them.
- Writes `eval_output/<name>_points_known/` in the same format as `sam3d.ipynb`, and its table to `eval_output/benchmark_results/pipeline_points_tables.csv`, with a video of every step in `eval_output/videos/`. CPU only, ~10 min on a laptop with the videos (environment `sam4d`).

### 4. `pipeline_mesh.ipynb`: one surface car (needs `pipeline_points.ipynb` and SAM 3D's meshes)
- Starts from the result of `pipeline_points.ipynb` and SAM 3D's mesh of every frame (`sam3d.ipynb` with `SAVE_MESH = True`), and fixes one problem per step, each scored with the benchmark: (1) one closed surface for the whole video, by a vote of the frames' meshes as volumes (tolerant, so that thin parts survive), placed with the poses of `pipeline_points`; (2) tracking that surface with its exact outline; (3) fitting its length, width and height to the SAM 3 masks; (4) a separate version to look at: one SAM 3D mesh with its own colours on the poses of step 3. It also lists what was tried and left out, and why every setting has its value.
- Same rules as `pipeline_points.ipynb`: never the ground truth, never the frame rate.
- Writes `eval_output/<name>_mesh_known/` (step 3) and `eval_output/<name>_mesh_nice_known/` (step 4) in the format of `sam3d.ipynb` plus the triangles (`faces`, see `benchmark/README.md`), its table to `eval_output/benchmark_results/pipeline_mesh_tables.csv`, and a video of every step in `eval_output/videos/`. CPU only (environment `sam4d`); steps 2-3 take tens of minutes.

### 5. `benchmark/`: scoring against ground truth
- Reads the results of any method in that format and the sequence's ground truth, and computes the metrics: position, orientation, size, 2D masks, consistency over time, realism. Rules and definitions: [benchmark/README.md](benchmark/README.md).
- `baseline.ipynb` scores the raw output of `sam3d.ipynb` (both camera modes, both simulated sequences) and writes the tables to `eval_output/benchmark_results/baseline_*.csv`: the reference every improvement is compared to. It also saves a video of every run in `eval_output/videos/` (`benchmark/video.py`), to check the results by eye.

### 6. `tools/`: real videos and digital-twin videos
- `calibrate_from_video.py` (environment `.venv-sam3d`, GPU): an approximate calibration for a video without one, so that
  `sam3d.ipynb` (`CAMERA_MODE = "known"`), `pipeline_points.ipynb` and `pipeline_mesh.ipynb` can run on it. The empty
  road is the per-pixel median of a window of frames; MoGe v1 (the depth model inside SAM 3D) gives the field of view
  and an up-to-scale point map of it; RANSAC fits the ground plane; the scale comes from the lane markings, whose
  spacing is set to a standard 3.5 m lane (`--lane`). Writes `camera.json` (z up, ground at 0), the background image and
  `calib_check.png` (a 1 m ground grid and the lane marks found, to check by eye). Every distance and size scales with
  the lane-width assumption.
- `twin_video.py` (environment `sam4d`): the original video on top and the reconstruction below, every car of a result
  folder (e.g. `<name>_mesh_nice_known`) drawn with the run's camera into the scene without the cars (the benchmark's
  empty background, or `--bg`). Between reconstructed frames the poses are interpolated (position linearly, rotation
  along the shortest arc); `--nolabel` writes clean frames for figures.
- `mesh_choice.py`, `mesh_choice_report.py`: an experiment on how step 4 of `pipeline_mesh.ipynb` should choose its single
  SAM 3D mesh (results in History and results).

## Quick start

1. Clone with the submodule:
   ```bash
   git clone --recurse-submodules git@github.com:alessionovel/sam4d.git
   # or with HTTPS:  git clone --recurse-submodules https://github.com/alessionovel/sam4d.git
   # already cloned without it:  git submodule update --init
   ```
2. Set up the environments and the model access: see [docs/SETUP.md](docs/SETUP.md). `sam3.ipynb` and `sam3d.ipynb` need two separate GPU environments (their dependencies conflict); the benchmark and the analysis notebooks run in a small laptop environment (`sam4d`).
3. Get the input video, either from the [example data](#example-data) or your own, and put it next to the notebooks as `input_video.mp4`.
4. Run `sam3.ipynb` with the `.venv-sam3` kernel, top to bottom.
5. Run `sam3d.ipynb` with the `.venv-sam3d` kernel, top to bottom (Linux with an NVIDIA GPU only, see [Hardware](#hardware)). For the example video: `VIDEO_PATH = "input_video.mp4"`, `SAM3_OUTPUT_DIR = "./sam3_output"`, `CAMERA_MODE = "estimate"` and a few frames, e.g. `FRAME_NUMBERS = [192]` (35 cars x 300 frames would take hours).
6. To measure against ground truth: `sam3.ipynb` and `sam3d.ipynb` on a simulated sequence, then `baseline.ipynb`, `pipeline_points.ipynb` and (with `SAVE_MESH = True`) `pipeline_mesh.ipynb` with the `sam4d` kernel (`environment.yml`; laptop, no GPU), see [docs/EVALUATION.md](docs/EVALUATION.md).
7. On a real video without calibration: `tools/calibrate_from_video.py` on a window of the video, then `sam3d.ipynb` with `CAMERA_MODE = "known"`, `CAMERA_FILE` = that `camera.json`, `SAVE_MESH = True` and the tracks and frames to reconstruct, `pipeline_points.ipynb` and `pipeline_mesh.ipynb` with `RUNS = ["<name>_sam3d_known"]` (runs without ground truth are processed, not scored), and `tools/twin_video.py <name>_mesh_nice_known --bg <background.png>`. The example video's run is in the release (`input_video_*.zip`).

## Example data

The [latest release](https://github.com/alessionovel/sam4d/releases/latest) always contains all the data published so far (see [docs/RELEASING.md](docs/RELEASING.md)):

| Asset | Contents |
|---|---|
| `input_video.mp4` | 1920x1080 traffic video (25 fps, 3084 frames) |
| `sam3_output.zip` | `sam3.ipynb` output for it: prompt `car`, `high` preset (processed at 1280x720), 300 frames at 12.5 fps, 35 tracked cars |
| `<sequence>_sequence.zip` | the simulated Vadena sequences with ground truth: `lap_01_slalom`, `lap_03_turntable`, `lap_02_circle` (the Kraken) and `lap_04_model3_turntable` (a stock CARLA Tesla Model 3, filmed like `lap_03_turntable`) (see [docs/EVALUATION.md](docs/EVALUATION.md)) |
| `<sequence>_sam3_output.zip` | `sam3.ipynb` output on `lap_01_slalom`, `lap_03_turntable` and `lap_04_model3_turntable` |
| `<sequence>_sam3d.zip` | `sam3d.ipynb` runs on them, `estimate` and `known` camera |
| `<sequence>_points.zip` | `pipeline_points.ipynb` result on them (up to v0.5.x named `<sequence>_template.zip`, extracting to `eval_output/<sequence>_template_known/`: rename that folder to `<sequence>_points_known/`) |
| `<sequence>_mesh.zip` | `pipeline_mesh.ipynb` results on them, steps 3 and 4 (from v0.6.0) |
| `benchmark_results.zip` | the tables and videos of `baseline.ipynb`, `pipeline_points.ipynb` and `pipeline_mesh.ipynb` |
| `<sequence>_sam3d_meshes.zip` | `sam3d.ipynb` runs with `SAVE_MESH = True` (known camera) on `lap_01_slalom`, `lap_03_turntable` and `lap_04_model3_turntable`: SAM 3D's mesh of every frame, the same mesh placed in the camera, and a preview video |
| `input_video_camera.zip` | the calibration of the example video estimated by `tools/calibrate_from_video.py` (frames 100-222): `camera.json`, the empty road, the check image (from v0.7.0) |
| `input_video_sam3d.zip`, `input_video_sam3d_meshes.zip` | `sam3d.ipynb` on 5 s of the example video (frames 100-222, SAM 3 tracks 6, 7, 8, 10: a small truck and three cars) with that camera, `known` mode: the `.npz` files, and the same run with SAM 3D's meshes (from v0.7.0) |
| `input_video_points.zip`, `input_video_mesh.zip` | `pipeline_points.ipynb` and `pipeline_mesh.ipynb` (steps 3 and 4) on that run (from v0.7.0) |
| `twin_videos.zip` | digital-twin videos (`tools/twin_video.py`) of the three simulated sequences and of the example video, with and without labels (from v0.7.0) |
| `mesh_choice.zip` | the tables of the step-4 mesh-choice experiment (`tools/mesh_choice.py`, from v0.7.0) |
| `SHA256SUMS` | checksums |

Large sequences are split into `_part1.zip` and `_part2.zip`: unzip both, they extract into the same `sequences/<name>/` folder.

Download them into `release/` (ignored by git) and unpack them in the repository root:

```bash
gh release download -R alessionovel/sam4d --pattern '*' -D release   # latest release, all assets
cd release
sha256sum -c SHA256SUMS                # macOS: shasum -a 256 -c SHA256SUMS
for z in *.zip; do unzip -q -o "$z" -d ..; done
cp input_video.mp4 ..
cd ..
```

The zips already contain their top-level folder (`sam3_output/`, `sequences/<name>/`, `eval_output/...`), so they land in the right place. Keep or delete `release/` afterwards. `baseline.ipynb`, `pipeline_points.ipynb` and then `pipeline_mesh.ipynb` can then be run directly.

Releases up to v0.2.x were made before the current layout: their SAM 3D runs are in `eval_output/<sequence>_sam3*` and `eval_output/<sequence>_gt_*` folders of the former `evaluate.ipynb` (the `_gt_` ones used the true masks as input), they also contain the output of the former single-frame `sam3d.ipynb` (`sam3d_output.zip`) and preview videos, and `lap_01_slalom`'s `camera.json` has no `ground_z`. From v0.3.0 those assets are replaced by the ones above. `lap_02_circle` has not been run with the current notebooks yet (it needs `sam3.ipynb` and `sam3d.ipynb` on a GPU): the results below are on `lap_01_slalom`, `lap_03_turntable` and `lap_04_model3_turntable` only.

With `sam3_output/` in place, `sam3d.ipynb` can be run directly, without running SAM 3 first. Splats (`.ply`) can be viewed in a Gaussian-splat viewer such as [SuperSplat](https://superspl.at/editor); meshes (`.glb`) open in Blender or any glTF viewer.

## Hardware

Measured on an RTX 4090 (24 GB), Linux:

| Step | Setting | VRAM peak | Speed |
|---|---|---|---|
| SAM 3 | `high` preset: 300 frames, 1280x720, native 1008 px | ~8–9 GB | ~2–3 frames/s |
| SAM 3D | 5 objects of one frame (former single-frame notebook) | ~19 GB (13.7 GB just for the model), does not grow per object | ~1 min load, 7–14 s per object |

SAM 3D officially requires 32 GB of VRAM, but it runs on 24 GB as long as about 20 GB is free. SAM 3D Objects runs on Linux with an NVIDIA GPU only. SAM 3 also runs on Apple Silicon (MPS) or CPU, more slowly.

## Known limitations

- SAM 3D is a single-image model: `sam3d.ipynb` reconstructs each object in each frame from that view alone, with no fusion across frames (that is what methods built on top of it address).
- The methods work on points (the centres of SAM 3D's Gaussians) or, in `pipeline_mesh.ipynb`, on SAM 3D's meshes, not on the full Gaussian splats: `pipeline_points.ipynb` draws its car as dots, with gaps. The runs in `eval_output/` and in the releases have no `.ply` files (made with `SAVE_PLY = False`). `pipeline_mesh.ipynb` needs SAM 3D's meshes (`SAVE_MESH = True`, or `*_sam3d_meshes.zip`), released for `lap_01_slalom`, `lap_03_turntable` and `lap_04_model3_turntable`.
- Small, distant or occluded objects give poor reconstructions. The `low` SAM 3 preset (640 px) hurts quality noticeably.
- SAM 3 memory still grows slowly with video length (~20 MB per frame), so clips much longer than 300 frames may need a lower preset.
- `pipeline_mesh.ipynb` runs on one CPU core and processes the cars one after another: about 15-30 minutes per car
  (four cars of the example video: 1 h 50 min). The cars are independent: running one copy per car (`TRACKS = [id]`)
  in parallel gives the same results in the time of one car.
- On a real video the calibration is only estimated (`tools/calibrate_from_video.py`): every distance and size rests on
  the lane-width assumption, and a car is reconstructed only while its mask is large enough and not cut by the border.

See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) for problems found during setup and their fixes.

## History and results so far

What changed, and what was learnt with code that no longer exists (it is in the git history and in the releases up to
v0.2.x).

**Changes (December 2026)**
- `smooth_template.ipynb` was renamed `pipeline_points.ipynb` (its results are now in `eval_output/<sequence>_points_known/`), and the code it shares with `pipeline_mesh.ipynb` moved to `pipeline.py`. Results unchanged, bit for bit.
- The benchmark scores and draws surfaces too: a result may store its triangles (`faces`), and then the outline, the realism and the videos draw them filled.
- `pipeline_mesh.ipynb` was added: one surface car from SAM 3D's per-frame meshes, on top of `pipeline_points.ipynb` (results below).
- `pipeline.py`: `quat_wxyz` (rotation to quaternion, used when saving) failed for exact 180° rotations, where its sign
  trick reads a -0.0 as negative; it is now SciPy's conversion (the same quaternion everywhere else). It never happened
  on the simulated sequences; on the example video, cars driving straight at the camera hit it.
- `tools/calibrate_from_video.py` and `tools/twin_video.py` were added, and the whole pipeline was run on 5 s of the
  example traffic video (results below). `tools/mesh_choice.py`: an experiment on step 4 of `pipeline_mesh.ipynb`.

**Changes (November 2026)**
- `evaluate.ipynb` (SAM 3D per frame + metrics) was split: reconstruction in `sam3d.ipynb`, scoring in `benchmark/`.
  the former `baseline.ipynb` (tables of the runs) was rewritten on top of the benchmark; the former single-frame `sam3d.ipynb` (5 cars of one frame of
  the example video, `.ply`/`.glb` and a combined scene) was replaced by the current `sam3d.ipynb` with `FRAME_NUMBERS`,
  `SAVE_PLY`, `SAVE_MESH`. `tools/render_reconstruction.py` (video of a reconstruction with the real car removed) was
  removed: it read the former output format.
- **Pipelines no longer see the ground truth.** Before, `evaluate.ipynb` chose the frames to reconstruct and the SAM 3
  detection with the ground truth, could take the ground height from the car's true pose and the frame rate from
  `gt.csv`, and could give SAM 3D the true masks (`MASK_SOURCE = "gt"`). Now frames are chosen from the SAM 3 masks,
  masks by SAM 3 track ID, the ground height only from the calibration, and true masks are never an input.
- Not rebuilt yet: the top view of the trajectory and the overlay video of the former `evaluate.ipynb`
  (`baseline.ipynb` and `pipeline_points.ipynb` plot the errors over the frames).
- **Size measure changed** (benchmark): the size is now measured on the occupied 5 cm voxels instead of the 1-99%
  box of the points, which cut the thin parts with few points and made unevenly sampled reconstructions look up to
  ~10% smaller (see `benchmark/README.md`). The numbers below use the new measure; the former one is still reported.
  With the former measure the turntable `known` height looked right only because distance and size errors cancelled.
- `smooth_template.ipynb` (now `pipeline_points.ipynb`) was added: the experiments done outside the repository (one template per car, tracked on the
  ground), rewritten step by step on top of the benchmark. One part of those experiments was dropped while porting:
  estimating the tyres' contact height from the masks, which turned out to be noise (see the notebook).

**Results of SAM 3 + SAM 3D per frame** (SAM 3 masks, 3 frames/s; `lap_01_slalom` 20 frames, `lap_03_turntable`
69-76; medians)

| | slalom `estimate` | slalom `known` | turntable `estimate` | turntable `known` |
|---|---|---|---|---|
| centre error | 10.4 m | 0.24 m | 9.2 m | 1.17 m |
| rotation error | 12.3° | 12.2° | 3.6° | 3.6° |
| frames with front/back swapped | 2 | 2 | 5-7 | 5-7 |
| height error (as predicted / at the true distance) | -88% / -7% | -3% / -6% | -87% / +47% | +13% / +4% |
| reprojection IoU | 0.60 | 0.65 | 0.36 | 0.75 |

- **`estimate`**: the car is on the right viewing ray (lateral error 1-2 cm) but 8-11x too close and too small. On the
  turntable SAM 3D also assumes a focal length 0.64x the true one (narrow 29° lens).
- **`known`** (SAM 3D given a metric point map from the calibration and the ground plane, added to `evaluate.ipynb`
  in November 2026 and kept in `sam3d.ipynb`) fixes the scale. On the turntable the car is still ~1.2 m too far and
  ~12% too large; at the true distance its size is about right. Open question: the ground-plane scaling with a low
  (2 m) camera. Rotation does not change.
- **Front/back swaps are label swaps**: in those frames the reconstruction drawn in the image is right, SAM 3D only
  labels the front as the back and compensates in the pose.
- **SAM 3 is not the bottleneck**: its masks have IoU 0.91-0.97 with the true ones, and runs that gave SAM 3D the true
  masks had similar errors (slalom `known`: centre 0.19 m with true masks vs 0.24 m with SAM 3's).
- **Over time** (`known`): the size changes from frame to frame (CV 5-7%), the centre jumps up to 0.4-0.6 m between consecutive
  frames and the orientation flips 2-4 times. Each frame is reconstructed on its own: this is what methods built on top
  of SAM 3 + SAM 3D should fix.

**Results of `pipeline_points.ipynb`** (same frames, `known` camera; SAM 3D per frame -> steps 1-5)

| | slalom | turntable |
|---|---|---|
| centre error | 0.24 -> 0.15 m | 1.18 -> 0.05 m |
| rotation error | 12.2° -> 4.4° | 3.6° -> 0.8° |
| frames with front/back swapped | 2 -> 0 | 5 -> 0 |
| size change between frames (CV) | 6.7% -> 0 | 5.4% -> 0 |
| jump between consecutive frames (median / max) | 0.14 / 0.41 -> 0.04 / 0.08 m | 0.11 / 0.64 -> 0.01 / 0.04 m |
| reprojection IoU | 0.65 -> 0.77 | 0.75 -> 0.88 |
| realism (held-out frames) | 15.9 -> 20.1 dB | 13.8 -> 17.4 dB |
| size error at the true distance (L / W / H) | -1 / +6 / -6% -> -5 / +3 / -8% | 0 / +10 / +4% -> -6 / +4 / -7% |

The car becomes consistent and more accurate; its size is mixed: ~5% too short and 7-8% too low at the true
distance, but closer in width. Open problems: see Future work.

**A stock road car: `lap_04_model3_turntable`** (December 2026, release v0.5.0). CARLA's Tesla Model 3 filmed like
the Kraken turntable (same place, light and lens; camera 16.5 m away so the car fills the same ~12% of the frame;
76 frames at 3 frames/s; `known` camera unless stated):

| | Kraken turntable, per frame | Model 3, per frame | Model 3, `pipeline_points.ipynb` |
|---|---|---|---|
| centre error | 1.18 m | 0.39 m (0.29 m too close) | 0.23 m (0.22 m too far) |
| rotation error | 3.6° | 6.1° | 6.1° |
| frames with front/back swapped | 5 | 0 | 0 |
| size error at the true distance (L / W / H) | 0 / +10 / +4% | -2 / 0 / +3% | -8 / +7 / -5% |
| reprojection IoU | 0.75 | 0.82 | 0.93 |
| jump between consecutive frames (median / max) | 0.11 / 0.64 m | 0.08 / 0.31 m | 0.03 / 0.13 m |
| realism (held-out frames) | 13.8 dB | 13.6 dB | 17.0 dB |

- SAM 3D does clearly better per frame on an ordinary car than on the Formula Student car: a third of the centre
  error, no front/back swaps, the size within 3% at the true distance, and its meshes overlap the SAM 3 masks with a
  median IoU of 0.86 (Kraken 0.76). SAM 3's masks are also better (IoU 0.99 with the true ones, Kraken 0.97).
- The orientation is worse (6° instead of 3.6°) and `pipeline_points.ipynb` does not fix it; it improves the centre,
  the jitter and the fit to the masks, but overshoots in depth and makes the car ~8% too short. Its steps were tuned
  on the Kraken.
- CARLA's box for the Model 3 is loose (it stands off the body, mostly in width), so the true size is a little
  smaller than the reference: the width errors are slightly pessimistic.
- `estimate` camera: the car is ~24x too close (centre error 15.9 m; SAM 3D assumes a focal length 0.55x the true one).

**Results of `pipeline_mesh.ipynb`** (December 2026; same frames, `known` camera; `pipeline_points.ipynb` -> step 3)

| | slalom | Kraken turntable | Model 3 |
|---|---|---|---|
| centre error | 0.15 -> 0.16 m | 0.05 -> 0.07 m | 0.23 -> 0.07 m |
| rotation error | 4.4° -> 4.1° | 0.84° -> 0.69° | 6.1° -> 0.8° |
| size error at the true distance (L / W / H) | -5 / +3 / -8% -> -3 / -2 / +1% | -6 / +4 / -7% -> +1 / -3 / 0% | -8 / +7 / -5% -> -2 / -2 / -2% |
| reprojection IoU (points: discs; mesh: filled surface) | 0.77 -> 0.79 | 0.88 -> 0.88 | 0.93 -> 0.94 |
| jump between consecutive frames (median / max) | 0.04 / 0.08 -> 0.04 / 0.13 m | 0.012 / 0.04 -> 0.005 / 0.02 m | 0.03 / 0.13 -> 0.02 / 0.07 m |
| realism (held-out frames) | 20.1 -> 20.3 dB | 17.4 -> 17.7 dB | 17.0 -> 20.0 dB |

- A closed surface instead of points: no holes, thin parts (wings, roll bar) kept by a tolerant vote of the frames'
  meshes. Tracking its exact outline and fitting its proportions to the masks fixes the Model 3 (the drifts of the
  heading of `pipeline_points.ipynb`, up to 50°, are gone) and the ~5% short length; the Kraken stays about the same
  (2 cm worse centre on the turntable, one larger jump between frames on the slalom).
- Step 4 (one SAM 3D mesh with its own colours, on the poses of step 3) looks the most like a car but is not more
  accurate: proportions of a single frame, colours without the light of the video (realism 15.1-15.7 dB).
- Numbers from a run on an Apple Silicon Mac. Steps 2-4 change slightly from one computer to another (a few
  millimetres, tenths of a degree: the simplification of the triangles is not bit-identical across platforms);
  `pipeline_points.ipynb` gives the same result everywhere.

**Appearance with three judges** (December 2026, `tools/appearance_scores.py`, `appearance_tables.csv` in
`benchmark_results.zip`). Held-out frames as for the realism; PSNR / SSIM / LPIPS (LPIPS: lower is better):

| | slalom | Kraken turntable | Model 3 |
|---|---|---|---|
| SAM 3D per frame, `known` | 15.9 / 0.59 / 0.38 | 13.8 / 0.51 / 0.41 | 13.6 / 0.44 / 0.52 |
| `pipeline_points` | 20.1 / 0.69 / 0.35 | 17.4 / 0.62 / 0.34 | 17.0 / 0.52 / 0.48 |
| `pipeline_mesh` step 3 | 20.3 / 0.71 / 0.32 | 17.7 / 0.63 / 0.32 | 20.0 / 0.68 / 0.35 |
| `pipeline_mesh` step 4 (one SAM 3D mesh) | 15.6 / 0.63 / 0.33 | 15.1 / 0.58 / 0.34 | 15.6 / 0.57 / 0.37 |

- The three judges agree that step 3 is the best on every sequence and that the fusion improves on SAM 3D per frame.
- They disagree on step 4: PSNR rates it below `pipeline_points`, LPIPS above it on all three sequences (0.328 vs
  0.351, 0.337 vs 0.341, 0.370 vs 0.484), which matches how it looks.

**A real video with an estimated camera** (December 2026, release v0.7.0). 5 s of the example video (frames 100-222,
SAM 3 at 12.5 fps), the four vehicles large enough to reconstruct (SAM 3 tracks 6, 7, 8, 10: 44, 38, 41 and 31 usable
frames; the other cars stay below 0.5% of the image or touch the border).
- Camera from the video: MoGe's field of view 28.0°, the ground plane from 57 000 of 60 000 points, lane lines at
  -5.2, -1.7, +1.8 and +4.2 m (two of three spacings exactly 3.5 m): the camera is 7.2 m above the road.
- The sizes support the scale: SAM 3D gives the small truck 4.6 x 2.6 x 2.4 m and the cars 3.7-4.9 m in length and
  about 1.7 m in height. `pipeline_mesh.ipynb` fits the silhouettes with a mask IoU of 0.82-0.90 and changes the
  proportions by -10% to +12% (track 10 shortest, track 8 longest).
- The twin video (`twin_videos.zip`) shows the four vehicles in their lanes at the right place and size; without ground
  truth this can only be judged by eye. Times on pino: SAM 3D 27 min (154 car-frames), `pipeline_points.ipynb` 4 min,
  `pipeline_mesh.ipynb` 1 h 50 min on one core (see Known limitations).

**Choosing the single mesh of step 4** (December 2026, experiment, `tools/mesh_choice.py`, `mesh_choice.zip`). Every
frame's SAM 3D mesh (20 / 69 / 76 candidates) was placed on the step-3 car and scored without the ground truth on the
even frames (outline vs SAM 3 masks, typicality, colours vs the video: raw, gain-corrected, SSIM, LPIPS) and with it on
the held-out frames (realism PSNR, SSIM, LPIPS).
- With SAM 3D's own colours the three judges disagree on the best mesh (on the Model 3 the best by realism is 53rd of
  76 by LPIPS), so no rule wins everywhere; "outline + raw colours" is the steadiest. Correcting the colours' gain per
  frame before comparing made the choice worse.
- More triangles help much more than the choice: 120 000 triangles look far better than 20 000.
- Recoloured from the video, any mesh gets close to step 3's numbers but the colours smear.
- By eye, the current outline-only choice of step 4 was preferred, so `pipeline_mesh.ipynb` is unchanged.

**Future work**

- **Render with the full Gaussian splats.** The points we use are the centres of SAM 3D's Gaussians: they carry the
  geometry (where the car is, how big, which way it points), but not its appearance (each Gaussian's size, rotation
  and opacity). Splats would not make the reconstruction itself easier: SAM 3D's per-frame splats change shape and
  size, swap front and back and jump between frames exactly like the points, so every step of
  `pipeline_points.ipynb` is still needed. Merging Gaussians from many frames into one model is also harder than
  voting points into voxels: it blurs and duplicates them unless they are re-optimised on the frames, and in our
  tests that optimisation made the centre worse. The plan is therefore hybrid: geometry and tracking on points, as
  now, and the full splat used only to draw the final car, moved with the tracked poses. That gives a solid,
  realistic car instead of dots. A splat-based silhouette might also fit the masks better than fixed-size discs, and
  reduce the ~5% short length: to be tested. It needs a `sam3d.ipynb` run with `SAVE_PLY = True` (GPU, ~10 minutes
  for both sequences) and a Gaussian renderer in the benchmark and the videos.
- **The missing data:** frame 2159 of `lap_01_slalom` (reconstructed only in `lap_01_slalom_sam3d_meshes.zip` so far) and the `lap_02_circle` sequence.
- **The size:** `pipeline_mesh.ipynb` fits the proportions of its surface to the masks (sizes within ~3%); the
  points of `pipeline_points.ipynb` are still ~5% short. The depth of the Model 3 still depends on the fitted size by
  ~10 cm.
- **The unknown camera:** `tools/calibrate_from_video.py` estimates it approximately, with the scale from an assumed lane
  width. More robust: the scale from the cars' own sizes or from several cues, vanishing points for the orientation,
  and a check of the calibration against known distances.
- **Speed:** run `pipeline_mesh.ipynb` (and the fits of `pipeline_points.ipynb`) in parallel over the cars.

## Models and licenses

- SAM 3: [`facebook/sam3`](https://huggingface.co/facebook/sam3) (gated)
- SAM 3D Objects: [`facebook/sam-3d-objects`](https://huggingface.co/facebook/sam-3d-objects) (gated) and [github.com/facebookresearch/sam-3d-objects](https://github.com/facebookresearch/sam-3d-objects) (included as a submodule, not modified)

Both models are released by Meta under the SAM License. The `sam-3d-objects` submodule keeps its own license.
