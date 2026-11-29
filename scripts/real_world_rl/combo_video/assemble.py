"""Sequential (never grid) labelled video from record.py output dirs: per frame side | wrist at full res, a label bar
(gap, policy mode, episode, outcome) and a step / seated indicator. Picks up to --n_succ successes and --n_fail failures
per dir, in env order.  python assemble.py --out <mp4> --title <str> --dirs <dir>:<label> [...] [--fps 10]"""
import argparse
import glob
import os

import shutil
import subprocess
import tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--title", required=True)
p.add_argument("--dirs", nargs="+", required=True)
p.add_argument("--n_succ", type=int, default=3)
p.add_argument("--n_fail", type=int, default=3)
p.add_argument("--fps", type=int, default=10)
a = p.parse_args()
try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    FONT_B = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
except OSError:
    FONT = FONT_B = ImageFont.load_default()
tmp = tempfile.mkdtemp(prefix="combo_video_")
count = [0]


def emit(img):
    img.save(os.path.join(tmp, f"f_{count[0]:06d}.png"))
    count[0] += 1
for spec in a.dirs:
    d, mode = spec.split(":", 1)
    seated = np.load(os.path.join(d, "rollout.npz"))["seated"]
    T, n = seated.shape
    succ = seated.any(0)
    pick = [i for i in range(n) if succ[i]][: a.n_succ] + [i for i in range(n) if not succ[i]][: a.n_fail]
    rate = f"{int(succ.sum())}/{n} succeeded"
    for k, i in enumerate(pick):
        first = int(np.argmax(seated[:, i])) if succ[i] else None
        outcome = f"SUCCESS, seated from step {first}" if succ[i] else "FAILURE, never seated"
        for t in range(T):
            side = Image.open(os.path.join(d, f"ep_{i:03d}", f"side_{t:03d}.jpg")).convert("RGB")
            wrist = Image.open(os.path.join(d, f"ep_{i:03d}", f"wrist_{t:03d}.jpg")).convert("RGB")
            W, H = side.width + wrist.width, side.height
            canvas = Image.new("RGB", (W, H + 92), (24, 24, 24))
            canvas.paste(side, (0, 92)); canvas.paste(wrist, (side.width, 92))
            dr = ImageDraw.Draw(canvas)
            dr.text((12, 8), a.title, font=FONT_B, fill=(235, 235, 235))
            dr.text((12, 36), f"{mode} | episode {k + 1}/{len(pick)} | {outcome}", font=FONT,
                    fill=(120, 220, 140) if succ[i] else (240, 140, 120))
            on = bool(seated[t, i])
            dr.text((12, 64), f"step {t + 1:3d}/{T} | this batch: {rate} | left: side cam, right: wrist cam", font=FONT,
                    fill=(200, 200, 200))
            if on:
                dr.rectangle([W - 140, 62, W - 12, 88], fill=(40, 160, 80))
                dr.text((W - 128, 64), "SEATED", font=FONT_B, fill=(255, 255, 255))
            emit(canvas)
        for _ in range(a.fps):  # 1 s hold on the last frame
            emit(canvas)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", os.path.join(tmp, "f_%06d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.out], check=True)
shutil.rmtree(tmp)
print(f"[assemble] wrote {a.out}")
