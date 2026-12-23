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
