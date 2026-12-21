# Releases and the submodule

This repository versions three kinds of things differently:

- **code** (notebooks, docs) is committed normally;
- **third-party code** (SAM 3D Objects) is a pinned git submodule;
- **data** (input video and outputs) is published as GitHub Release assets, never committed.

## The `sam-3d-objects` submodule

`sam-3d-objects/` is [facebookresearch/sam-3d-objects](https://github.com/facebookresearch/sam-3d-objects), pinned to the commit the notebooks were tested with:

| Pinned commit | Upstream date | Tested with |
|---|---|---|
| `f91db41` ("SA-3DAO Release - README Update (#190)") | 2026-06-02 | `.venv-sam3d` as in [SETUP.md](SETUP.md), RTX 4090 |

The submodule is used as is. Don't commit changes inside it: local fixes go in the notebook or the docs (see [TROUBLESHOOTING.md](TROUBLESHOOTING.md)).

### Common commands

```bash
git clone --recurse-submodules git@github.com:alessionovel/sam4d.git   # fresh clone
git submodule update --init                                            # after a plain clone
git submodule update                                                   # after a pull that moved the pin
git submodule status                                                   # show the pinned commit
```

`git pull` does not update the submodule's files by itself. Run `git submodule update` afterwards, or set `git config submodule.recurse true` once.

### Updating the pin to a newer upstream version

Only do this deliberately, after testing:

```bash
cd sam-3d-objects
git fetch origin
git checkout <new-commit>
# reinstall .venv-sam3d if upstream requirements changed (SETUP.md, section 2),
# then run sam3d.ipynb end to end and compare against the last release
cd ..
git add sam-3d-objects
git commit -m "Update sam-3d-objects to <short-sha>: <reason>"
```

Update the table above in the same commit.

## Data releases

**The latest release always contains all the current data**: every input and every output of the current code, not only what is new. `gh release download -R alessionovel/sam4d --pattern '*'` (no tag) therefore always gets everything. A new release copies the assets of the previous one and adds or replaces what changed; assets that the current code no longer produces or reads (an old format) are dropped, and stay in the older releases as history. Each release is tagged on the commit whose notebooks (and submodule pin) produced its newest outputs, so data and code stay linked.

### Naming

- Tags: `vMAJOR.MINOR.PATCH` (`v0.1.0`, `v0.2.0`, ...). Bump MINOR when an experiment is added (new video, sequence, prompt or settings), PATCH to fix assets. Results that are still running when a release is made are added to that same release when they finish.
- Assets, always with the same names so the download commands keep working:

| Asset | Contents |
|---|---|
| `input_video.mp4` | the example input video |
| `sam3_output.zip` | example `sam3_output/` folder (extracts to `sam3_output/`) |
| `sam3d_output.zip` | releases up to v0.2.x only: output of the former single-frame `sam3d.ipynb` |
| `<sequence>_sequence.zip` | an evaluation sequence (extracts to `sequences/<name>/`) |
| `<sequence>_sam3_output.zip` | `sam3.ipynb` output on it (extracts to `eval_output/sam3_<sequence>/`) |
| `<sequence>_sam3d.zip` | `sam3d.ipynb` runs on it (extracts to `eval_output/<sequence>_sam3d_<camera mode>/`) |
| `<sequence>_points.zip` | `pipeline_points.ipynb` result on it (extracts to `eval_output/<sequence>_points_known/`; up to v0.5.x `<sequence>_template.zip`, from `smooth_template.ipynb`) |
| `<sequence>_mesh.zip` | `pipeline_mesh.ipynb` results on it (extracts to `eval_output/<sequence>_mesh_known/` and `eval_output/<sequence>_mesh_nice_known/`) |
| `<sequence>_sam3d_meshes.zip` | `sam3d.ipynb` run with `SAVE_MESH = True` on it, with the camera-frame meshes and a preview video (extracts to `eval_output/meshes/`) |
| `benchmark_results.zip` | the tables and videos of `baseline.ipynb`, `pipeline_points.ipynb` and `pipeline_mesh.ipynb` (extracts to `eval_output/benchmark_results/` and `eval_output/videos/`) |
| `<sequence>_eval_output.zip` | releases up to v0.2.x: runs of the former `evaluate.ipynb` (extract to `eval_output/<sequence>_*/`) |
| `<sequence>_*.mp4`, `.gif` | releases up to v0.2.x: preview videos of those runs (from v0.3.0 the videos are in `benchmark_results.zip`) |
| `input_video_camera.zip` | the example video's calibration estimated by `tools/calibrate_from_video.py` (extracts to `eval_output/input_video_camera/`) |
| `input_video_sam3d.zip` | `sam3d.ipynb` on the example video with that camera, `.npz` files only (extracts to `eval_output/input_video_sam3d_known/`) |
| `input_video_sam3d_meshes.zip` | the same run with SAM 3D's meshes (extracts to `eval_output/meshes/input_video_sam3d_known/`, where `pipeline_mesh.ipynb` reads them) |
| `input_video_points.zip`, `input_video_mesh.zip` | `pipeline_points.ipynb` and `pipeline_mesh.ipynb` on that run (extract to `eval_output/input_video_points_known/`, `_mesh_known/`, `_mesh_nice_known/`) |
| `twin_videos.zip` | `tools/twin_video.py` videos, `twin_<sequence>.mp4` and `_clean.mp4` (extracts to `eval_output/videos/`) |
| `mesh_choice.zip` | the tables of the `tools/mesh_choice.py` experiment (extracts to `eval_output/mesh_choice/`) |
| `blender_intersection_sequence.zip` | the Blender intersection (both cameras, masks, `camera.json`, `gt.csv`; extracts to `blender/out/blender_intersection/`, see `blender/README.md`) |
| `blender_intersection_sam3_output.zip`, `_sam3d.zip`, `_sam3d_meshes.zip`, `_points.zip`, `_mesh.zip` | the pipeline on its camera A, as for the other sequences |
| `blender_twin_videos.zip` | the clip and the twin put back into the scene, filmed by both cameras (extracts to `blender/out/`) |
| `SHA256SUMS` | `sha256sum` of every other asset |

Each asset must be under GitHub's 2 GB per-file limit.

### Release notes

The release notes record what is needed to reproduce the run:
- **sam3.ipynb:** prompts, preset, number of frames, fps, resolution, number of tracked objects;
- **sam3d.ipynb:** sequence or video, `CAMERA_MODE`, `TRACKS`, `FRAMES`, `MIN_MASK_AREA`, `SKIP_BORDER`, seed (all in `run_info.json`);
- **pipeline_points.ipynb:** the `sam3d.ipynb` runs it started from, `SMOOTH_PERIOD` (also in `run_info.json`);
- **pipeline_mesh.ipynb:** the runs it started from, `VOXELS`, `THICKEN`, `THIN`, `MESH_FACES`, `FIT_FACES` (also in `run_info.json`) and the computer it ran on (steps 2-4 differ slightly between platforms);
- **hardware:** GPU and measured VRAM peaks.

See [v0.2.0](https://github.com/alessionovel/sam4d/releases/tag/v0.2.0) for an example.

### Creating a release

Run the notebooks that produced the outputs to completion first; outputs from a crashed run are inconsistent. Then, from the repository root:

```bash
# 1. make sure the notebooks and the submodule pin that produced the outputs are committed and pushed
git status && git submodule status

# 2. start from everything in the current latest release
mkdir -p dist
(cd dist && gh release download -R alessionovel/sam4d --pattern '*' && sha256sum -c SHA256SUMS && rm SHA256SUMS)

# 3. add or replace the new assets (zips keep the top-level folder, see the naming table), e.g.
zip -q -r dist/<sequence>_sam3d.zip eval_output/<sequence>_sam3d_*
(cd dist && sha256sum * > SHA256SUMS)

# 4. tag and publish as the latest release
git tag -a vX.Y.Z -m "<short description>"
git push origin vX.Y.Z
gh release create vX.Y.Z --verify-tag --latest --title "vX.Y.Z: <short description>" --notes-file notes.md dist/*

# 5. verify the upload
(mkdir -p /tmp/check && cd /tmp/check && gh release download vX.Y.Z -R alessionovel/sam4d && sha256sum -c SHA256SUMS)
```

To add results that finished after the release was made, upload them to the same release (`gh release upload vX.Y.Z <files>`), then upload the regenerated `SHA256SUMS` with `--clobber` and update the notes (`gh release edit vX.Y.Z --notes-file notes.md`).

Delete `dist/` afterwards. The release notes keep one section per experiment, so they describe everything the release contains.

### Before publishing

The repository is public, and so are its releases. Check that:
- the video's license allows redistribution, with attribution in the release notes if it requires it;
- you're OK publishing what's visible in it: faces and license plates also appear in the frames, masks and textures of both output zips;
- `sam3_output/run_info.json` and the `run_info.json` of `sam3d.ipynb` runs contain absolute paths of the machine that produced them.
