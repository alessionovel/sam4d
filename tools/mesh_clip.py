"""Preview clip of the per-frame SAM 3D meshes: real frame | mesh drawn in the camera | mesh alone, fixed view.

Needs the camera-frame meshes (tools/mesh_to_camera.py) and a CUDA GPU (PyTorch3D, environment .venv-sam3d).

Usage: python tools/mesh_clip.py eval_output/meshes/<run> sequences/<sequence> <out.mp4> [fps]
"""
import sys, glob, json, subprocess
from pathlib import Path
import numpy as np, cv2, torch, trimesh
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (PerspectiveCameras, FoVPerspectiveCameras, look_at_view_transform, RasterizationSettings,
                                MeshRenderer, MeshRasterizer, HardPhongShader, PointLights, TexturesVertex)

run, seq, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
fps = float(sys.argv[4]) if len(sys.argv) > 4 else 6
dev = torch.device("cuda")
K = np.array(json.load(open(seq / "camera.json"))["K"], float)
files = sorted(glob.glob(str(run / "track_000" / "frame_*[0-9].glb")))
frames = [int(Path(p).stem.split("_")[1]) for p in files]
H, W = cv2.imread(str(seq / "rgb" / f"{frames[0]:06d}.png")).shape[:2]


def load(p):
    m = trimesh.load(p, force="mesh", process=False)
    v = torch.tensor(np.asarray(m.vertices), dtype=torch.float32, device=dev)
    f = torch.tensor(np.asarray(m.faces), dtype=torch.int64, device=dev)
    c = torch.tensor(np.asarray(m.visual.vertex_colors)[:, :3] / 255.0, dtype=torch.float32, device=dev)
    return v, f, c


def mask_of(npz):
    d = np.load(npz)
    return np.unpackbits(d["mask"])[: int(np.prod(d["mask_shape"]))].reshape(d["mask_shape"]).astype(bool)


# crop: 16:9 box that follows the car (centred on each frame's SAM 3 mask), one size for the whole clip
boxes = {}
for p, f in zip(files, frames):
    ys, xs = np.where(mask_of(p.replace(".glb", ".npz")))
    boxes[f] = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, xs.ptp(), ys.ptp())
cw = int(min(W, max(480, max(max(b[2], b[3] * 16 / 9) for b in boxes.values()) * 1.4))); ch = int(cw * 9 / 16)
PW, PH = 640, 360

# camera-frame renderer (OpenCV K -> PyTorch3D screen-space camera; vertices flipped to x left, y up)
cam = PerspectiveCameras(focal_length=((K[0, 0], K[1, 1]),), principal_point=((K[0, 2], K[1, 2]),),
                         image_size=((H, W),), in_ndc=False, device=dev)
light = PointLights(device=dev, location=((0, 0, 0),), ambient_color=((0.55,) * 3,), diffuse_color=((0.45,) * 3,),
                    specular_color=((0.05,) * 3,))
r_cam = MeshRenderer(MeshRasterizer(cam, RasterizationSettings(image_size=(H, W), faces_per_pixel=1, bin_size=0,
                                                                max_faces_per_bin=None)),
                     HardPhongShader(dev, cam, light))
# fixed 3/4 view of the mesh in SAM 3D's own object space (glb is y-up)
R, T = look_at_view_transform(dist=2.0, elev=20, azim=35, device=dev)
ocam = FoVPerspectiveCameras(R=R, T=T, fov=35, device=dev)
olight = PointLights(device=dev, location=((2, 3, 2),), ambient_color=((0.55,) * 3,), diffuse_color=((0.45,) * 3,),
                     specular_color=((0.05,) * 3,))
r_obj = MeshRenderer(MeshRasterizer(ocam, RasterizationSettings(image_size=(PH, PW), faces_per_pixel=1, bin_size=0,
                                                                 max_faces_per_bin=None)),
                     HardPhongShader(dev, ocam, olight))

tmp = out.with_suffix(".raw.mp4")
vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (3 * PW, PH))
font = cv2.FONT_HERSHEY_SIMPLEX
for p, f in zip(files, frames):
    img = cv2.imread(str(seq / "rgb" / f"{f:06d}.png"))
    with torch.no_grad():
        v, fc, c = load(p.replace(".glb", "_camera.glb"))
        v = v * torch.tensor([-1.0, -1.0, 1.0], device=dev)
        rgba = r_cam(Meshes([v], [fc], TexturesVertex([c])))[0].cpu().numpy()
        vo, fo, co = load(p)
        obj = r_obj(Meshes([vo], [fo], TexturesVertex([co])))[0].cpu().numpy()
    a = rgba[..., 3:4] > 0
    over = np.where(a, rgba[..., :3][..., ::-1] * 255, img * 0.55).astype(np.uint8)
    m = mask_of(p.replace(".glb", ".npz"))
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(over, cs, -1, (60, 220, 60), 3)
    x0 = int(np.clip(boxes[f][0] - cw / 2, 0, W - cw)); y0 = int(np.clip(boxes[f][1] - ch / 2, 0, H - ch))
    crop = lambda im: cv2.resize(im[y0:y0 + ch, x0:x0 + cw], (PW, PH), interpolation=cv2.INTER_AREA)
    ob = np.where(obj[..., 3:4] > 0, obj[..., :3][..., ::-1] * 255, 235).astype(np.uint8)
    panels = [crop(img), crop(over), ob]
    for im, t in zip(panels, (f"frame {f}", "SAM 3D mesh in the camera (green: SAM 3 mask)", "mesh, SAM 3D object space")):
        cv2.rectangle(im, (0, 0), (PW, 26), (0, 0, 0), -1)
        cv2.putText(im, t, (8, 19), font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    vw.write(np.hstack(panels))
vw.release()
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                "-movflags", "+faststart", str(out)], check=True)
tmp.unlink()
print("saved", out, len(frames), "frames")
