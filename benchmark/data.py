"""Benchmark data.

The simulated sequences give two kinds of information, kept apart on purpose:

- what a PIPELINE may use: the camera calibration (intrinsics, pose, ground height) and the output of SAM 3
  (one mask per tracked object per processed frame, with its track ID). Never the frame rate, never the ground truth;
- what only the BENCHMARK may read: the ground truth (the car's true pose and size, the true masks).

Which frames a pipeline works on is decided from the SAM 3 masks alone (`usable_frames`).
"""
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SEQUENCES = ROOT / "sequences"
EVAL_OUTPUT = ROOT / "eval_output"


# ---------------------------------------------------------------- camera calibration (pipelines may use it)
@dataclass
class Camera:
    """Static, ideal pinhole camera. Camera frame: OpenCV (x right, y down, z forward). World: z up, metres."""
    K: np.ndarray           # 3x3 intrinsics
    width: int
    height: int
    R_wc: np.ndarray        # rotation camera -> world
    t_wc: np.ndarray        # camera position in the world
    ground_z: float         # height of the ground plane in the world

    def cam_to_world(self, p):
        return np.asarray(p) @ self.R_wc.T + self.t_wc

    def world_to_cam(self, p):
        return (np.asarray(p) - self.t_wc) @ self.R_wc

    def project(self, p_cam):
        """Pixel coordinates (u, v) of points in the camera frame."""
        p = np.asarray(p_cam, float)
        return p[:, :2] / p[:, 2:3] * [self.K[0, 0], self.K[1, 1]] + [self.K[0, 2], self.K[1, 2]]


def load_camera(sequence):
    """Calibration of a sequence in sequences/ (see load_camera_file)."""
    return load_camera_file(SEQUENCES / sequence / "camera.json")


def load_camera_file(path):
    """Calibration from a camera.json. The ground height must be in it (or in traj.json next to it): there is
    deliberately no fallback, in particular never from the car's ground truth."""
    path = Path(path)
    cam = json.load(open(path))
    world = cam.get("world") or cam.get("rh_world")
    traj = json.load(open(path.parent / "traj.json")) if (path.parent / "traj.json").exists() else {}
    ground_z = cam.get("ground_z", (world or {}).get("ground_z", traj.get("ground_z")))
    if world is None or ground_z is None:
        raise ValueError(f"{path}: camera pose or ground height missing from the calibration")
    return Camera(K=np.array(cam["K"], float), width=int(cam["width"]), height=int(cam["height"]),
                  R_wc=np.array(world["R_world_from_cam_opencv"], float), t_wc=np.array(world["position_m"], float),
                  ground_z=float(ground_z))


def frame_image(sequence, frame):
    """A frame of the video (RGB, uint8). Pipelines may use it."""
    return np.array(Image.open(SEQUENCES / sequence / "rgb" / f"{frame:06d}.png").convert("RGB"))


def all_frames(sequence):
    return sorted(int(p.stem) for p in (SEQUENCES / sequence / "rgb").glob("*.png"))


IMG_EXTS = {".png", ".jpg", ".jpeg"}


class Frames:
    """The frames of a video, by frame number: a video file (frame number = index in the video) or a folder of frames
    named by number (000000.png, ...), like VIDEO_PATH in sam3.ipynb."""

    def __init__(self, path):
        self.path = Path(path)
        if self.path.is_dir():
            self.files = {int(p.stem): p for p in sorted(self.path.iterdir()) if p.suffix.lower() in IMG_EXTS and p.stem.isdigit()}
            self.cap = None
        else:
            import cv2
            self.files = None
            self.cap = cv2.VideoCapture(str(self.path))
            if not self.cap.isOpened():
                raise FileNotFoundError(f"cannot open {self.path}")

    def numbers(self):
        if self.files is not None:
            return sorted(self.files)
        import cv2
        return list(range(int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))))

    def __contains__(self, frame):
        return frame in self.files if self.files is not None else 0 <= frame < len(self.numbers())

    def image(self, frame):
        """RGB uint8."""
        if self.files is not None:
            return np.array(Image.open(self.files[frame]).convert("RGB"))
        import cv2
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, bgr = self.cap.read()
        if not ok:
            raise IndexError(f"frame {frame} not in {self.path}")
        return bgr[..., ::-1].copy()


# ---------------------------------------------------------------- SAM 3 output (pipelines may use it)
@dataclass
class Sam3Output:
    """Masks of a sam3.ipynb run, indexed by the sequence's frame number and by SAM 3's track ID."""
    dir: Path
    frames: list                                     # frame numbers SAM 3 processed (with or without masks)
    files: dict = field(default_factory=dict)        # frame -> {track_id: mask file}
    size: tuple = None                               # (width, height) of the sequence


    def tracks(self):
        return sorted({t for d in self.files.values() for t in d})

    def mask(self, frame, track):
        """Binary mask at the sequence's resolution, or None if the track has no mask in that frame."""
        p = self.files.get(frame, {}).get(track)
        if p is None:
            return None
        m = np.array(Image.open(p).convert("L")) > 127
        if self.size and (m.shape[1], m.shape[0]) != tuple(self.size):     # as the former evaluate.ipynb: bilinear, > 0.5
            import cv2
            m = cv2.resize(m.astype(np.float32), tuple(self.size), interpolation=cv2.INTER_LINEAR) > 0.5
        return m


def load_sam3(sam3_dir, camera=None, size=None):
    """Read tracks.csv and run_info.json of a sam3.ipynb output folder. Masks are returned at the size of `camera`
    (or `size` = (width, height)), resized if SAM 3 ran at another resolution."""
    d = Path(sam3_dir)
    info = json.load(open(d / "run_info.json"))
    frames = info.get("source_frames")
    if frames is None:
        n = len(list((d / "frames").glob("frame_*.png")))
        frames = [info["start_frame"] + i * info["interval"] for i in range(n)]
    files = {}
    with open(d / "tracks.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["mask_file"]:
                files.setdefault(frames[int(r["frame"])], {})[int(r["object_id"])] = d / r["mask_file"]
    size = (camera.width, camera.height) if camera else size
    return Sam3Output(dir=d, frames=list(frames), files=files, size=size)


def heldout_frames(usable):
    """Frames on which realism is measured: every other usable frame (2nd, 4th, ...). A method may take colours
    only from the pixels of the OTHER usable frames (it may still use these frames' masks, e.g. to track)."""
    return list(usable[1::2])


def usable_frames(sam3, track, min_area=0.005, skip_border=True):
    """Frames a pipeline works on, decided from the SAM 3 mask only: the track has a mask, the mask covers at least
    `min_area` of the image (car not too small) and, with skip_border, does not touch the image border (car not cut).
    Returns (kept, skipped) where skipped maps frame -> reason."""
    kept, skipped = [], {}
    for f in sam3.frames:
        m = sam3.mask(f, track)
        if m is None:
            skipped[f] = "no mask"; continue
        if m.mean() < min_area:
            skipped[f] = f"area {m.mean():.2%} < {min_area:.1%}"; continue
        if skip_border and (m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()):
            skipped[f] = "touches the border"; continue
        kept.append(f)
    return kept, skipped


# ---------------------------------------------------------------- ground truth (ONLY the benchmark reads it)
@dataclass
class GroundTruth:
    """True pose of the car in every frame (one car per simulated sequence), its size, the true masks."""
    sequence: str
    table: object             # gt.csv as {frame: row dict}
    size_lwh: np.ndarray      # true box size: length, width, height (m)

    def pose(self, frame):
        """Rotation car -> camera (car axes: x forward, y left, z up) and centre of the car's box in the camera frame."""
        r = self.table[frame]; g = lambda k: float(r[k])
        return _quat_to_R(g("cam_qw"), g("cam_qx"), g("cam_qy"), g("cam_qz")), np.array([g("cam_x"), g("cam_y"), g("cam_z")])

    def mask(self, frame, shape):
        p = SEQUENCES / self.sequence / "masks" / f"{frame:06d}.png"
        return np.array(Image.open(p).convert("L")) > 127 if p.exists() else np.zeros(shape, bool)


def has_ground_truth(sequence):
    """True if sequences/<sequence>/ has a ground truth (gt.csv): a real video, even calibrated, has none."""
    return (SEQUENCES / sequence / "gt.csv").exists()


def load_ground_truth(sequence):
    seq = SEQUENCES / sequence
    with open(seq / "gt.csv", newline="") as fh:
        table = {int(r["frame"]): r for r in csv.DictReader(fh)}
    traj = json.load(open(seq / "traj.json")) if (seq / "traj.json").exists() else {}
    if "bbox_extent" not in traj:
        raise ValueError(f"{sequence}: true size (traj.json bbox_extent) missing")
    return GroundTruth(sequence=sequence, table=table, size_lwh=2 * np.array(traj["bbox_extent"], float))


def _quat_to_R(w, x, y, z):
    n = np.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
