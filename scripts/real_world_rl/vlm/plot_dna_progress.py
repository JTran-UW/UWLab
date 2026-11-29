# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Task progress over the episode from dna_progress.py runs (one panel per episode; simulator-seated steps shaded).

    python plot_dna_progress.py --run dna=<dir> --run naive=<dir> --out <png> [--title ...]
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, help="label=dir")
    p.add_argument("--out", required=True)
    p.add_argument("--title", default="D&A task progress over the episode (local Qwen3-VL-8B)")
    a = p.parse_args()
    runs = []
    for spec in a.run:
        label, d = spec.split("=", 1)
        runs.append((label, {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(d, "ep_*.json"))}))
    eps = sorted(set().union(*[set(r) for _, r in runs]))
    ncol = 4
    nrow = (len(eps) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.5 * nrow + 0.9), dpi=150, sharex=True, sharey=True,
                             squeeze=False)
    fig.patch.set_facecolor("#fcfcfb")
    for ax, ep in zip(axes.flat, eps):
        ax.set_facecolor("#fcfcfb")
        ref = next(r[ep] for _, r in runs if ep in r)
        first = ref["gt_first_success_step"]
        if ref["gt_success_any"] and first is not None:
            ax.axvspan(first, 160, color="#1baf7a", alpha=0.12, lw=0)
            ax.axvline(first, color="#1baf7a", lw=1.0, ls="--")
        for (label, r), c in zip(runs, COLORS):
            if ep in r:
                ax.plot(r[ep]["steps"], r[ep]["progress"], color=c, lw=1.8, marker="o", ms=3.5)
        gt = f"sim: seated from step {first}" if ref["gt_success_any"] else "sim: never seated"
        ax.set_title(f"{ep}  ({gt})", fontsize=8.5, color="#1a1a19", loc="left")
        ax.set_xlim(0, 160)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(axis="y", color="#e8e7e2", lw=0.7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#c3c2b7")
        ax.tick_params(colors="#5f5e5a", labelsize=7.5)
    for ax in axes.flat[len(eps):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("episode step (10 Hz)", fontsize=8, color="#5f5e5a")
    for ax in axes[:, 0]:
        ax.set_ylabel("predicted progress", fontsize=8, color="#5f5e5a")
    handles = [plt.Line2D([], [], color=c, lw=1.8, marker="o", ms=3.5) for (_, _), c in zip(runs, COLORS)]
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#1baf7a", alpha=0.25))
    fig.legend(handles, [f"D&A method: {l}" for l, _ in runs] + ["simulator: peg seated"], loc="lower center",
               ncol=len(handles), frameon=False, fontsize=8.5)
    fig.suptitle(a.title, x=0.01, ha="left", fontsize=10.5, color="#1a1a19")
    plt.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
