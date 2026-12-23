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
│   ├── HISTORY.md          # Development history and detailed experiment results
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
  SAM 3D mesh (detailed results in [docs/HISTORY.md](docs/HISTORY.md)).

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

## Development history and experiment results

The detailed change log, intermediate results and future work are in [docs/HISTORY.md](docs/HISTORY.md).

## Models and licenses

- SAM 3: [`facebook/sam3`](https://huggingface.co/facebook/sam3) (gated)
- SAM 3D Objects: [`facebook/sam-3d-objects`](https://huggingface.co/facebook/sam-3d-objects) (gated) and [github.com/facebookresearch/sam-3d-objects](https://github.com/facebookresearch/sam-3d-objects) (included as a submodule, not modified)

Both models are released by Meta under the SAM License. The `sam-3d-objects` submodule keeps its own license.
