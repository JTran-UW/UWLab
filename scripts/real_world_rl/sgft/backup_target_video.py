# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Video of rollout episodes (backup_target_rollout.py output) with a live plot of the expected backup target.

    python backup_target_video.py --dir <rollout out dir> --out <mp4> [--episodes 0,3] [--n_seated 2] [--fps 10]
"""

from __future__ import annotations

import argparse
import os

import cv2
import imageio.v2 as imageio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

S = 448
BLUE, GREEN, INK, MUTED, GRID = "#2a78d6", "#1baf7a", "#1a1a19", "#5f5e5a", "#e8e7e2"


def plot_panel(target, reward, seated, t, ylim, w_px=2 * S, h_px=330):
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(w_px / 100, h_px / 100), dpi=100, sharex=True,
                                  gridspec_kw={"height_ratios": [3.2, 1], "hspace": 0.12})
    fig.patch.set_facecolor("#fcfcfb")
    steps = np.arange(len(target))
    for a in (ax, axr):
        a.set_facecolor("#fcfcfb")
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a.spines[sp].set_color("#c3c2b7")
        a.tick_params(colors=MUTED, labelsize=8)
        a.grid(axis="y", color=GRID, lw=0.7)
        on = np.where(seated)[0]
        if len(on):
            a.axvspan(on[0] - 0.5, len(target) - 0.5, color=GREEN, alpha=0.10, lw=0)
    ax.plot(steps, target, color="#c3c2b7", lw=1.2)
    ax.plot(steps[: t + 1], target[: t + 1], color=BLUE, lw=2.0)
    ax.plot([t], [target[t]], "o", color=BLUE, ms=6, mec="#fcfcfb", mew=1.5)
    ax.axvline(t, color=INK, lw=0.8, alpha=0.5)
    ax.set_ylim(*ylim)
    ax.set_ylabel("E[backup target]", fontsize=8.5, color=MUTED)
    axr.bar(steps[: t + 1], reward[: t + 1], width=1.0, color=GREEN, lw=0)
    axr.set_ylim(min(0.0, reward.min()) * 1.1 - 1e-3, max(reward.max() * 1.15, 0.01))
    axr.set_ylabel("reward", fontsize=8.5, color=MUTED)
    axr.set_xlabel("episode step (10 Hz)", fontsize=8.5, color=MUTED)
    axr.set_xlim(-1, len(target))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.96, bottom=0.14)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", default="")
    p.add_argument("--n_seated", type=int, default=2)
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--npz", default="rollout.npz")
    a = p.parse_args()
    z = np.load(os.path.join(a.dir, a.npz))
    target, reward, seated, term = z["target"], z["reward"], z["seated"], z["terminated"]
    T, n = target.shape
    eps = [int(x) for x in a.episodes.split(",")] if a.episodes else [i for i in range(n) if seated[:, i].any()][: a.n_seated]
    pad = 0.06 * (target.max() - target.min() + 1e-6)
    ylim = (target.min() - pad, target.max() + pad)
    w = imageio.get_writer(a.out, fps=a.fps, codec="libx264", quality=7, macro_block_size=8)
    for i in eps:
        first = int(np.argmax(seated[:, i])) if seated[:, i].any() else None
        for t in range(T):
            d = os.path.join(a.dir, f"ep_{i:03d}")
            side = cv2.cvtColor(cv2.imread(os.path.join(d, f"side_{t:03d}.jpg")), cv2.COLOR_BGR2RGB)
            wrist = cv2.cvtColor(cv2.imread(os.path.join(d, f"wrist_{t:03d}.jpg")), cv2.COLOR_BGR2RGB)
            cams = np.concatenate([cv2.resize(side, (S, S)), cv2.resize(wrist, (S, S))], axis=1)
            head = np.full((70, 2 * S, 3), 18, np.uint8)
            gt = f"seated from step {first}" if first is not None else "never seated"
            cv2.putText(head, f"ep_{i:03d} ({gt})   backup: {z['backup']}, n_steps {int(z['n_steps'])}, gamma^n "
                        f"{float(z['gamma_n']):.3f}, alpha_src {float(z['alpha']):.4f}", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.47, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(head, f"step {t:3d}   E[target] {target[t, i]:6.3f}   reward {reward[t, i]:.3f}   "
                        f"{'SEATED' if seated[t, i] else 'not seated'}{'   TERMINATED' if term[t, i] else ''}",
                        (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (60, 200, 80) if seated[t, i] else (235, 235, 235),
                        2, cv2.LINE_AA)
            panel = plot_panel(target[:, i], reward[:, i], seated[:, i], t, ylim)
            panel = cv2.resize(panel, (2 * S, panel.shape[0] * 2 * S // panel.shape[1]))
            frame = np.concatenate([head, cams, panel], axis=0)
            frame = frame[: frame.shape[0] // 8 * 8]
            w.append_data(frame)
        print(f"[video] ep_{i:03d}: target {target[:, i].min():.2f}..{target[:, i].max():.2f}, seated from {first}",
              flush=True)
    w.close()
    print(a.out)


if __name__ == "__main__":
    main()
