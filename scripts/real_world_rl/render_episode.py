# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Video of what the learner ingests for one episode: the stored 64x64 side / wrist images, the 19-D state, the
normalized action, and the label's reward / success per step, plus the done / time-out flags (learner.ingest).

    python render_episode.py --root <session dir> [--episode -1] [--out <mp4>] [--scale 6]

Also checks the label against the recording: success == info_operator_success, reward == 0.1 x success + penalties.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import cv2
import imageio.v2 as imageio
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol  # noqa: E402
from labelers.penalties import sim_penalties  # noqa: E402

FONT = cv2.FONT_HERSHEY_SIMPLEX


def fmt(v) -> str:
    return " ".join(f"{x:+.2f}" for x in np.asarray(v).ravel())


def timeline(reward, success, t, w, h=60) -> np.ndarray:
    img = np.full((h, w, 3), 30, np.uint8)
    T = len(reward)
    xs = (np.arange(T) * (w - 1) / max(T - 1, 1)).astype(int)
    for x, s in zip(xs, success):
        if s:
            img[: h // 3, x : x + max(w // T, 1)] = (40, 180, 40)
    lo, hi = min(reward.min(), 0.0), max(reward.max(), 0.1)
    ys = (h - 4 - (reward - lo) / (hi - lo + 1e-9) * (h * 2 // 3 - 8)).astype(int)
    cv2.polylines(img, [np.stack([xs, ys], 1).astype(np.int32)], False, (0, 200, 255), 1, cv2.LINE_AA)
    cv2.line(img, (xs[min(t, T - 1)], 0), (xs[min(t, T - 1)], h - 1), (255, 255, 255), 1)
    cv2.putText(img, "label (green) / reward (orange)", (4, h - 6), FONT, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    return img


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--episode", type=int, default=-1, help="-1 = the last labeled episode")
    p.add_argument("--out", default="")
    p.add_argument("--scale", type=int, default=6)
    p.add_argument("--fps", type=float, default=10.0)
    a = p.parse_args()
    idx = a.episode
    if idx < 0:
        labeled = sorted(int(os.path.basename(f)[3:9]) for f in glob.glob(os.path.join(a.root, "labels", "ep_*.npz")))
        assert labeled, f"no labeled episodes in {a.root}"
        idx = labeled[-1]
    ep = protocol.read_episode(a.root, idx)
    T = ep["action"].shape[0]
    lab = protocol.read_label(a.root, idx, T)
    reward, success = lab["reward"].astype(np.float64), lab["success"].astype(bool)
    terminated = str(ep["end_reason"]) == "terminated"

    checks = []
    if "info_operator_success" in ep:
        checks.append(("label success == operator toggle", np.array_equal(success, ep["info_operator_success"])))
    if "info_action_env" in ep and "info_qd" in ep:
        want = 0.1 * success + sim_penalties(ep)
        checks.append((f"reward == 0.1 x success + penalties (max err {np.abs(reward - want).max():.1e})",
                       np.allclose(reward, want, atol=1e-5)))
        checks.append(("state[t+1][:7] == executed env action", np.allclose(ep["state"][1:, :7], ep["info_action_env"])))
    checks.append(("image (T+1, 6, 64, 64) uint8", ep["image"].shape == (T + 1, 6, 64, 64) and ep["image"].dtype == np.uint8))

    out = a.out or os.path.join(a.root, "videos", f"ep_{idx:06d}_learner_inputs.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    s = a.scale
    w = 2 * 64 * s
    head = [f"episode {idx} | policy v{int(ep['policy_version'])} | end {ep['end_reason']} | T {T} | "
            f"return {reward.sum():+.3f} | success steps {int(success.sum())}"]
    writer = imageio.get_writer(out, fps=a.fps, codec="libx264", quality=8, macro_block_size=8)
    for t in range(T + 1):
        im = ep["image"][t]
        cams = np.concatenate([im[:3].transpose(1, 2, 0), im[3:].transpose(1, 2, 0)], axis=1)
        cams = cv2.resize(cams, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        for x, name in ((4, "side (obs ch 0-2)"), (64 * s + 4, "wrist (obs ch 3-5)")):
            cv2.putText(cams, name, (x, 18), FONT, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
        st = ep["state"][t]
        lines = head + [f"obs t={t}:  state[0:7] prev action  {fmt(st[:7])}",
                        f"           state[7:13]             {fmt(st[7:13])}",
                        f"           state[13:19]            {fmt(st[13:19])}"]
        if t < T:
            last = t == T - 1
            lines += [f"action[{t}] (normalized)            {fmt(ep['action'][t])}",
                      f"reward[{t}] {reward[t]:+.4f}   label {'SUCCESS' if success[t] else '-'}   done "
                      f"{int(last)}   time_out {int(last and not terminated)}"]
        else:
            lines += ["final obs (bootstrap target of the last transition)", ""]
        panel = np.zeros((len(lines) * 20 + 8, w, 3), np.uint8)
        for i, line in enumerate(lines):
            cv2.putText(panel, line, (6, (i + 1) * 20), FONT, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        writer.append_data(np.concatenate([cams, panel, timeline(reward, success, t, w)], axis=0))
    writer.close()
    for name, ok in checks:
        print(f"[render] {'OK  ' if ok else 'FAIL'} {name}")
    print(f"[render] {head[0]} -> {out}")
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
