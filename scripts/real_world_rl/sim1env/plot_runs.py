"""Rolling success curves of 1-env finetune logs, one panel per group.

    python plot_runs.py --out <png> --title <t> --group "Baselines:ref=a.log,b_s1=b.log" --group "SGFT family:..."
"""
import argparse
import re

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8f5bd6", "#d63f6e", "#5f5e5a", "#17becf", "#8c564b", "#bcbd22"]


def success(path):
    s = open(path, errors="ignore").read()
    return np.array([float(x) for x in re.findall(r"end_of_episode_success_rate: ([0-9.]+)", s)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--title", default="")
    p.add_argument("--group", action="append", required=True, help="Title:name=log,name=log")
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--window", type=int, default=15)
    p.add_argument("--ncols", type=int, default=0)
    a = p.parse_args()
    groups = []
    for g in a.group:
        title, runs = g.split(":", 1)
        groups.append((title, [r.split("=", 1) for r in runs.split(",") if r]))
    nc = a.ncols or len(groups)
    nr = (len(groups) + nc - 1) // nc
    fig, axes = plt.subplots(nr, nc, figsize=(5.6 * nc, 4.2 * nr), dpi=140, sharey=True, squeeze=False)
    for ax in axes.flat[len(groups):]:
        ax.axis("off")
    fig.patch.set_facecolor("#fcfcfb")
    for ax, (title, runs) in zip(axes.flat, groups):
        ax.set_facecolor("#fcfcfb")
        for (name, path), c in zip(runs, COLORS):
            try:
                sr = success(path)[: a.n]
            except FileNotFoundError:
                continue
            if len(sr) < a.window:
                continue
            roll = np.convolve(sr, np.ones(a.window) / a.window, mode="valid")
            ax.plot(np.arange(a.window, len(sr) + 1), roll, color=c, lw=1.8,
                    label=f"{name} (mean {sr.mean():.2f}, {len(sr)} eps)")
        ax.set_title(title, fontsize=10, loc="left", color="#1a1a19")
        ax.set_xlim(0, a.n)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(axis="y", color="#e8e7e2", lw=0.7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_xlabel("episode", fontsize=9, color="#5f5e5a")
        ax.legend(fontsize=7, frameon=True, framealpha=0.88, facecolor="#fcfcfb", edgecolor="#e8e7e2", loc="lower right")
    for row in axes:
        row[0].set_ylabel(f"success (rolling {a.window} episodes)", fontsize=9, color="#5f5e5a")
    if a.title:
        fig.suptitle(a.title, x=0.01, ha="left", fontsize=11, color="#1a1a19")
    plt.tight_layout()
    fig.savefig(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
