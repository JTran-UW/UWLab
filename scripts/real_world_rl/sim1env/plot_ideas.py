"""One panel per idea: the idea's seed-averaged rolling success (thick) + its individual seeds (thin) vs a reference.

    python plot_ideas.py --out <png> --ref "SAC=a.log,b.log,c.log" --idea "mix 50-ep=x.log,y.log" --idea ... [--ncols 3]
"""
import argparse
import re

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REF_C, IDEA_C, CMP_C = "#8a8984", "#2a78d6", "#eb6834"


METRICS = {
    "success": (r"end_of_episode_success_rate: ([0-9.]+)", 1.0, "success"),
    "q": (r"Mean actor loss: *([-0-9.]+)", -1.0, "Q (= -actor loss; alpha log pi ~ 0.02)"),
    "actor": (r"Mean actor loss: *([-0-9.]+)", 1.0, "actor loss"),
    "critic": (r"Mean critic loss: *([-0-9.]+)", 1.0, "critic loss (distributional CE)"),
}
METRIC = "success"


def success(path):
    pat, sign, _ = METRICS[METRIC]
    s = open(path, errors="ignore").read()
    v = np.array([float(x) for x in re.findall(pat, s)])
    if METRIC != "success":
        v = v[v != 0.0]
    return sign * v


def curves(paths, n, w):
    out = []
    for p in paths.split(","):
        sr = success(p)[:n]
        out.append((sr, np.convolve(sr, np.ones(w) / w, mode="valid") if len(sr) >= w else np.array([])))
    return out


def mean_curve(cs):
    """Mean over seeds up to the shortest seed (where every seed has data)."""
    L = min(len(c) for _, c in cs)
    return np.mean([c[:L] for _, c in cs], 0) if L else np.array([])


def label(name, cs, n):
    lens = [len(sr) for sr, _ in cs]
    if all(x >= n for x in lens):
        return f"{name} ({len(cs)} seed{'s' if len(cs) > 1 else ''}, mean {np.mean([sr.mean() for sr, _ in cs]):.2f})"
    if METRIC != "success":
        return f"{name} ({len(cs)} seeds, {','.join(map(str, lens))} eps)"
    return f"{name} ({len(cs)} seeds, partial: {','.join(map(str, lens))} eps)"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--title", default="")
    p.add_argument("--ref", required=True)
    p.add_argument("--idea", action="append", required=True)
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--window", type=int, default=25)
    p.add_argument("--ncols", type=int, default=3)
    p.add_argument("--metric", default="success", choices=list(METRICS))
    p.add_argument("--legend_loc", default="lower right")
    a = p.parse_args()
    global METRIC
    METRIC = a.metric
    w = a.window
    ref_name, ref_paths = a.ref.split("=", 1)
    ref = curves(ref_paths, a.n, w)
    ref_mean = mean_curve(ref)
    nc = a.ncols
    nr = (len(a.idea) + nc - 1) // nc
    fig, axes = plt.subplots(nr, nc, figsize=(5.0 * nc, 3.7 * nr), dpi=150, sharex=True, sharey=True, squeeze=False)
    fig.patch.set_facecolor("#fcfcfb")
    for ax in axes.flat[len(a.idea):]:
        ax.axis("off")
    for ax, spec in zip(axes.flat, a.idea):
        spec, cmp_spec = (spec.split("|", 1) + [None])[:2]
        name, paths = spec.split("=", 1)
        cs = curves(paths, a.n, w)
        ax.set_facecolor("#fcfcfb")
        for _, c in ref:
            ax.plot(np.arange(w, w + len(c)), c, color=REF_C, lw=0.8, alpha=0.35)
        ax.plot(np.arange(w, w + len(ref_mean)), ref_mean, color=REF_C, lw=2.0, label=label(ref_name, ref, a.n))
        for _, c in cs:
            ax.plot(np.arange(w, w + len(c)), c, color=IDEA_C, lw=0.8, alpha=0.35)
        if cmp_spec:
            cname, cpaths = cmp_spec.split("=", 1)
            cc = curves(cpaths, a.n, w)
            cm = mean_curve(cc)
            ax.plot(np.arange(w, w + len(cm)), cm, color=CMP_C, lw=1.8, ls="--", label=label(cname, cc, a.n))
        m = mean_curve(cs)
        ax.plot(np.arange(w, w + len(m)), m, color=IDEA_C, lw=2.4, label=label(name, cs, a.n))
        ax.set_title(name, fontsize=10, loc="left", color="#1a1a19")
        ax.set_xlim(0, a.n)
        if METRIC == "success":
            ax.set_ylim(-0.03, 1.03)
        ax.grid(axis="y", color="#e8e7e2", lw=0.7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=7, frameon=True, framealpha=0.9, facecolor="#fcfcfb", edgecolor="#e8e7e2", loc=a.legend_loc)
    for ax in axes[-1]:
        ax.set_xlabel("episode", fontsize=9, color="#5f5e5a")
    for row in axes:
        row[0].set_ylabel(f"{METRICS[METRIC][2]}, rolling {w} eps", fontsize=9, color="#5f5e5a")
    if a.title:
        fig.suptitle(a.title, x=0.01, ha="left", fontsize=11, color="#1a1a19")
    plt.tight_layout()
    fig.savefig(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
