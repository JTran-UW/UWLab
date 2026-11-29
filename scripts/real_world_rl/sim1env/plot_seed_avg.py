"""Seed-averaged success curves: per seed a trailing rolling mean, then the mean over seeds (band = min..max over seeds).
Solid where every seed has data, dotted where only some do.

    python plot_seed_avg.py --out <png> --method "SAC=a.log,b.log,c.log" --method "mix=..." [--window 15] [--n 150]
"""
import argparse
import re

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8f5bd6", "#d63f6e", "#5f5e5a", "#17becf"]


def success(path):
    s = open(path, errors="ignore").read()
    return np.array([float(x) for x in re.findall(r"end_of_episode_success_rate: ([0-9.]+)", s)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--title", default="")
    p.add_argument("--method", action="append", required=True)
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--window", type=int, default=15)
    p.add_argument("--bands", action="store_true")
    p.add_argument("--seeds", action="store_true", help="thin per-seed lines")
    a = p.parse_args()
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for spec, c in zip(a.method, COLORS):
        name, paths = spec.split("=", 1)
        curves = []
        for path in paths.split(","):
            sr = success(path)[: a.n]
            if len(sr) >= a.window:
                curves.append(np.convolve(sr, np.ones(a.window) / a.window, mode="valid"))
        if not curves:
            continue
        L = max(len(x) for x in curves)
        M = np.full((len(curves), L), np.nan)
        for i, x in enumerate(curves):
            M[i, : len(x)] = x
        cnt = np.sum(~np.isnan(M), 0)
        mean, lo, hi = np.nanmean(M, 0), np.nanmin(M, 0), np.nanmax(M, 0)
        ep = np.arange(a.window, a.window + L)
        full = cnt == len(curves)
        last_full = int(np.max(np.where(full)[0])) if full.any() else -1
        lens = [len(x) + a.window - 1 for x in curves]
        done = all(n >= a.n for n in lens)
        overall = np.mean([success(pth)[: a.n].mean() for pth in paths.split(",")]) if done else None
        stat = f"mean {overall:.2f}" if done else f"partial: eps/seed {','.join(map(str, lens))}"
        label = f"{name}  ({len(curves)} seed{'s' if len(curves) > 1 else ''}, {stat})"
        if a.bands:
            ax.fill_between(ep[: last_full + 1], lo[: last_full + 1], hi[: last_full + 1], color=c, alpha=0.08, lw=0)
        if a.seeds and len(curves) > 1:
            for x in curves:
                ax.plot(np.arange(a.window, a.window + len(x)), x, color=c, lw=0.8, alpha=0.3)
        ax.plot(ep[: last_full + 1], mean[: last_full + 1], color=c, lw=2.4, label=label)
    ax.set_xlim(0, a.n)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(axis="y", color="#e8e7e2", lw=0.7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("episode", fontsize=9.5, color="#5f5e5a")
    ax.set_ylabel(f"success, rolling {a.window} eps, mean over seeds", fontsize=9.5, color="#5f5e5a")
    ax.legend(fontsize=7.5, frameon=True, framealpha=0.9, facecolor="#fcfcfb", edgecolor="#e8e7e2", loc="lower right")
    if a.title:
        ax.set_title(a.title, fontsize=10, loc="left", color="#1a1a19")
    plt.tight_layout()
    fig.savefig(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
