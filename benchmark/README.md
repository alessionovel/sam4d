# Benchmark

Measures how well a method reconstructs a vehicle in 3D from video: position, orientation, size, shape, consistency
over time and appearance. It contains no method: methods write their results in a common format and the benchmark
scores them against the ground truth of the simulated sequences in `sequences/`.

```
benchmark/
├── data.py      sequences: camera calibration, SAM 3 output, frame selection, ground truth
├── metrics.py   reading a method's results, metrics, tables
└── video.py     a video of a result, to check it by eye
```

## The rule: pipelines never see the ground truth

| | May use | Must not use |
|---|---|---|
| **A pipeline** (SAM 3D, any new method) | the video frames; the SAM 3 masks and track IDs; the SAM 3D outputs; the camera calibration (intrinsics, pose, ground height) | anything from the ground truth (true poses, sizes, masks); the frame rate |
| **The benchmark** | everything, including the ground truth | – |

- **Which frames** a pipeline works on is decided from the SAM 3 masks alone (`data.usable_frames`): a frame is
  skipped when the track has no mask, when its mask covers less than 0.5% of the image (object too small) or when it
  touches the image border (object cut).
- **The ground height** must be in the sequence's calibration (`camera.json` or `traj.json`, `ground_z`). There is no
  fallback from the car's pose.
- **Colours** may be taken only from the pixels of the frames that are not held out (see Realism).

## A method's results

The format `sam3d.ipynb` writes for SAM 3D: one folder per object (`track_TTT/`) of `frame_NNNNNN.npz` files, one per frame, with

| Key | Content |
|---|---|
| `quat_wxyz`, `translation`, `scale` | pose of the object in the camera, PyTorch3D axes (x left, y up, z forward): `p = (scale * p_obj) @ R(q) + t` |
| `xyz_local` | points of the object in its own axes (any axes: they are aligned to the true ones by the benchmark) |
| `rgb` | colour of each point, 0-1 or 0-255 |
| `mask`, `mask_shape` | the mask the method was given (`np.packbits`) |
| `faces` (optional) | triangles over the points, `(n, 3)` indices into `xyz_local`: the object is a surface. The outline (`reproj IoU`), the realism and the videos then draw the filled triangles (far ones first, each with the mean colour of its 3 points) instead of a disc per point; the other metrics use the points (the vertices) as usual |

## Metrics

Computed on the usable frames that have a result. Unless stated, a table shows the **median over the frames**.

**Common steps**
1. **Axis alignment.** A method chooses its own axes for the object. One rotation from them to the true ones
   (x forward, y left, z up) is estimated over the whole sequence (robust mean) and applied to every frame. It uses
   the ground truth and is fitted on the same frames, so rotation errors measure consistency and are slightly
   optimistic.
2. **Centre** comes from the box around the object's points between their 1st and 99th percentile along each true
   axis (the ground truth gives the centre of the car's box).
3. **Size** (length, width, height along the true axes) is measured on the occupied voxels (`metrics.object_size`):
   the points, at the object's true scale, are put in 5 cm voxels, parts with less than 2% of the occupied voxels
   (stray points) are dropped, and the size is the full extent of the points left. It does not depend on how many
   points a part has, so a thin roll bar counts as much as the body.

   Until November 2026 the size was the 1-99% percentile box of the points, still reported as
   `L/W/H err at true dist, 1-99% box (%)`. That box cuts the parts with few points: a method whose points are
   spread unevenly (an averaged model, with sparse thin parts) looked up to ~10% smaller than one with the same shape
   and evenly spread points. The voxel size and the 2% threshold were fixed before computing the new numbers, from the
   point density (5 cm voxels hold about one point each on the surface of a 10-20 000-point car).

**3D, per frame**

| Metric | Meaning |
|---|---|
| `coverage` | frames with a result / usable frames |
| `mask IoU` | the mask the method was given (SAM 3) vs the true mask |
| `centre err (m)` | distance between predicted and true centre; `depth err` its part along the optical axis (negative = too close), `lateral err` the part across it |
| `rot err (deg)` | orientation error after the axis alignment; `rot err > 90` counts frames with front and back swapped |
| `|heading err| (deg)` | error of the forward direction on the ground |
| `L/W/H err (%)` | size error (occupied voxels, see above) |
| `L/W/H err at true dist (%)` | size error once the object is moved to its true distance (size x true distance / predicted distance): separates a wrong size from a wrong distance |
| `L/W/H err at true dist, 1-99% box (%)` | the same with the former size measure (percentile box), for comparison with earlier results |
| `reproj IoU` | the reconstruction drawn with the true camera vs the true mask |

**2D masks**: IoU, precision and recall of SAM 3 vs true, reprojection vs true, reprojection vs SAM 3. Precision
below recall means the first mask is too large or shifted.

**Over time** (consecutive frames only)

| Metric | Meaning |
|---|---|
| `size CV (%)` | variation of the predicted length (std / mean); ideal 0 |
| `step err (m)` | predicted displacement minus true displacement between two consecutive frames (median, max): jitter |
| `rel rot err (deg)` | predicted vs true rotation between two consecutive frames |
| `flips` | consecutive pairs whose relative rotation is wrong by more than 90 deg |

**Diagnostics** (why a result is off; they were in the former `evaluate.ipynb`)

| Metric | Meaning |
|---|---|
| `dist ratio (true/pred)` | true distance / predicted distance: a scale error (SAM 3D `estimate` places the car ~8-11x too close) |
| `focal ratio (implied/true)` | focal length the method implicitly used (the one that makes its points span its mask) / true one |
| `reproj IoU, own focal` | the reprojection drawn with that implied focal length: how well the reconstruction explains its own mask, whatever camera it assumed |

**Realism**

The reconstruction is drawn into the real frame with the car removed (empty background: per-pixel median of frames
where the car is elsewhere, inpainted where it never moves away) and compared with the real frame: PSNR in a box
around the car, at 1/2 resolution, median over the **held-out frames** (`data.heldout_frames`: every other usable
frame, the 2nd, 4th, ...). A method may take colours only from the other usable frames. A per-frame method such as
SAM 3D colours each frame from the frame itself, so the comparison is conservative for methods that follow the rule.

PSNR measures pixel differences and rewards average colours. Two more judges, on exactly the same images (same
held-out frames, same drawing, same box), are computed by `tools/appearance_scores.py` (it needs PyTorch and `lpips`
besides the `sam4d` environment): **SSIM** (structural similarity, higher is better) and **LPIPS** (a learned perceptual
distance, AlexNet, lower is better, closer to human judgement). The table is
`eval_output/benchmark_results/appearance_tables.csv`; its PSNR column reproduces the realism above.

## Known limits

- One car per sequence and no occlusion: the code reads SAM 3 track IDs, but only single-car accuracy can be measured.
- The rotation's axis alignment is fitted on the evaluated frames themselves.
- SAM 3D results produced before this benchmark (former `evaluate.ipynb`, copied into `eval_output/<sequence>_sam3d_*/`)
  were made on frames chosen with the ground truth: `lap_01_slalom` misses frame 2159, which the SAM 3 rule keeps
  (coverage 20/21). Running `sam3d.ipynb` on it reconstructs only that frame.

## Videos

`video.render(preds, sequence, usable, path)` writes an mp4 (H.264 with ffmpeg, in the `sam4d` environment). The
notebooks save the videos without embedding them, to keep the notebooks small. One row of three panels per frame:
1. the real frame, around the car;
2. the reconstruction drawn into the scene without the car, from the real camera;
3. the scene from the side, with a virtual camera that follows the car (90 deg from the real one, from above):
   errors along the real camera's line of sight, invisible in panel 2, show up here. Ground grid every metre.

Green: the true box of the car, its front (arrow) and its path; orange: the predicted ones, with the centre, size
and axes the metrics use. Like the realism score, the videos use the ground truth (empty background, boxes): they
are for evaluation only. `baseline.ipynb`, `pipeline_points.ipynb` and `pipeline_mesh.ipynb` save them in
`eval_output/videos/`.
