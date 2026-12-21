"""Side-by-side video of the Blender test: rows = cameras, columns = real cars | reconstructed twin (each labelled).
   python compose.py <out.mp4> <label row 1> <real dir 1> <twin dir 1> [<label row 2> <real dir 2> <twin dir 2> ...]
Frames are the PNGs named NNNNNN.png that exist in every folder; each panel is scaled to 960x540."""
import sys, subprocess, tempfile, os
from pathlib import Path
import cv2, numpy as np

out = sys.argv[1]; a = sys.argv[2:]
rows = [a[i:i + 3] for i in range(0, len(a), 3)]
names = sorted(set.intersection(*[{p.name for p in Path(d).glob('*.png')} for r in rows for d in r[1:]]))


def label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (25, 25, 25), -1)
    cv2.putText(img, text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


tmp = tempfile.mkdtemp()
for i, n in enumerate(names):
    grid = []
    for lab, real, twin in rows:
        r = label(cv2.resize(cv2.imread(f'{real}/{n}'), (960, 540), interpolation=cv2.INTER_AREA), f'{lab}: real cars')
        t = label(cv2.resize(cv2.imread(f'{twin}/{n}'), (960, 540), interpolation=cv2.INTER_AREA), f'{lab}: ' + os.environ.get('TWIN_LABEL', 'digital twin'))
        grid.append(np.hstack([r, np.full((540, 6, 3), 255, np.uint8), t]))
    img = np.vstack(sum([[g, np.full((6, g.shape[1], 3), 255, np.uint8)] for g in grid], [])[:-1])
    cv2.putText(img, f'frame {int(n[:-4])}', (img.shape[1] - 170, img.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(f'{tmp}/{i:06d}.png', img)
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', '30', '-i', f'{tmp}/%06d.png', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                '-crf', '20', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', out], check=True)
print('saved', out, len(names), 'frames')
