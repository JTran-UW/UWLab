# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sequential video of real eval episodes: full-res side camera | 64 px policy inputs (side over wrist).

    python make_real_eval_video.py --out <mp4> <eval dir>:<episode>[,<episode>...] [...]
"""

from __future__ import annotations

import argparse
import os

import imageio.v2 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

POL = 240


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("runs", nargs="+", help="<eval dir>:<ep>[,<ep>...]")
    a = p.parse_args()
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    eps = [(d, int(e)) for spec in a.runs for d, es in [spec.rsplit(":", 1)] for e in es.split(",")]
    w = iio.get_writer(a.out, fps=a.fps, codec="libx264", quality=8, macro_block_size=8)
    for d, e in eps:
        img = np.load(os.path.join(d, "episodes", f"{e:03d}", "rollout.npz"))["image"]
        side = iio.get_reader(os.path.join(d, "videos", str(e), "0.mp4"))
        n, T = side.count_frames(), len(img)
        for i in range(n):
            t = min(i * T // n, T - 1)
            pol = [np.asarray(Image.fromarray(img[t, c:c + 3].transpose(1, 2, 0)).resize((POL, POL), Image.NEAREST))
                   for c in (0, 3)]
            cam = Image.fromarray(side.get_data(i))
            ImageDraw.Draw(cam).text((10, 8), f"episode {e}", font=font, fill=(255, 255, 255))
            w.append_data(np.concatenate([np.asarray(cam), np.concatenate(pol, 0)], 1))
        print(f"[video] episode {e}: {n} frames", flush=True)
    w.close()
    print(a.out)


if __name__ == "__main__":
    main()
