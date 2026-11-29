"""Per gap: side-camera frame on top, V_src return distribution vs the Monte Carlo branch returns below, one frame per
source state; plus a summary of E[V_src] vs the MC mean over the trajectory.

    python render_video.py --root runs/value_transfer [--gaps none kp fric mass] [--fps 2]
"""
import argparse
import glob
import os

import imageio.v2 as imageio
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

V_C, MC_C, INK, MUTED, BG = "#2a78d6", "#eb6834", "#1a1a19", "#5f5e5a", "#fcfcfb"
NAMES = {"none": "no gap", "kp": "OSC kp x2.5", "fric": "friction (peg mu 3.5, hole mu 1.2)", "mass": "mass (peg 2.0 kg)"}


def load(root, gap):
    src = torch.load(os.path.join(root, gap, "source.pt"), weights_only=False)
    rets, alive = {}, {}
    for f in glob.glob(os.path.join(root, gap, "branch_*.pt")):
        b = torch.load(f, weights_only=False)
        if b["horizon"] < 400:
            continue
        for s, r, a in zip(b["states"], b["returns"], b["alive"]):
            rets[s], alive[s] = r.numpy(), a.numpy()
    return src, rets, alive


def frame(src, rets, alive, t, xlim, ymax, gap):
    bins = src["bins"].numpy()
    width = bins[1] - bins[0]
    p = src["vsrc_probs"][t].numpy()
    fig = plt.figure(figsize=(7.2, 8.4), dpi=110)
    fig.patch.set_facecolor(BG)
    ax_img = fig.add_axes([0.2, 0.47, 0.6, 0.5])
    ax_img.imshow(src["frames"][t].numpy(), interpolation="nearest")
    ax_img.axis("off")
    ax_img.set_title(f"{NAMES[gap]}  -  step {t}", fontsize=11, color=INK, loc="left")
    ax = fig.add_axes([0.11, 0.08, 0.84, 0.32])
    ax.set_facecolor(BG)
    ev = float((p * bins).sum())
    ax.plot(bins, p, color=V_C, lw=2.0, label=f"V_src(s) predicted   mean {ev:.2f}")
    if t in rets:
        r = rets[t]
        edges = np.append(bins - width / 2, bins[-1] + width / 2)
        h, _ = np.histogram(np.clip(r, bins[0], bins[-1]), bins=edges)
        ax.bar(bins, h / len(r), width=width, color=MC_C, alpha=0.55,
               label=f"Monte Carlo, {len(r)} branches   mean {r.mean():.2f}")
        ax.axvline(r.mean(), color=MC_C, lw=1.5, ls="--")
        if (~alive[t]).any():
            ax.text(0.99, 0.62, f"{int((~alive[t]).sum())} branches terminated (abnormal)", transform=ax.transAxes,
                    ha="right", fontsize=8, color=MUTED)
    ax.axvline(ev, color=V_C, lw=1.5, ls="--")
    ax.set_xlim(*xlim)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("discounted return (gamma 0.99, 400-step horizon)", fontsize=9, color=MUTED)
    ax.set_ylabel("probability", fontsize=9, color=MUTED)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--gaps", nargs="*", default=["none", "kp", "fric", "mass"])
    ap.add_argument("--fps", type=float, default=2.0)
    a = ap.parse_args()
    summary = {}
    for gap in a.gaps:
        if not os.path.exists(os.path.join(a.root, gap, "source.pt")):
            print(f"{gap}: no source.pt")
            continue
        src, rets, alive = load(a.root, gap)
        bins = src["bins"].numpy()
        T = len(src["frames"])
        allr = np.concatenate([rets[t] for t in rets]) if rets else np.array([0.0])
        evs = np.array([float((src["vsrc_probs"][t].numpy() * bins).sum()) for t in range(T)])
        lo = min(np.percentile(allr, 0.5), evs.min()) - 1.5
        hi = max(np.percentile(allr, 99.5), evs.max()) + 1.5
        width = bins[1] - bins[0]
        ymax = 0.05
        for t in range(T):
            ymax = max(ymax, float(src["vsrc_probs"][t].max()))
            if t in rets:
                h, _ = np.histogram(np.clip(rets[t], bins[0], bins[-1]),
                                    bins=np.append(bins - width / 2, bins[-1] + width / 2))
                ymax = max(ymax, h.max() / len(rets[t]))
        frames = [frame(src, rets, alive, t, (lo, hi), ymax * 1.08, gap) for t in range(T)]
        out = os.path.join(a.root, f"value_transfer_{gap}.mp4")
        imageio.mimsave(out, frames, fps=a.fps, macro_block_size=1)
        summary[gap] = (evs, {t: rets[t].mean() for t in rets}, {t: rets[t].std() for t in rets})
        print(f"{out}: {T} frames, {len(rets)} states with branches")
    if summary:
        fig, axes = plt.subplots(1, len(summary), figsize=(4.2 * len(summary), 3.6), dpi=130, sharey=True)
        axes = np.atleast_1d(axes)
        fig.patch.set_facecolor(BG)
        for ax, (gap, (evs, mc, sd)) in zip(axes, summary.items()):
            ax.set_facecolor(BG)
            ax.plot(np.arange(len(evs)), evs, color=V_C, lw=2, label="E[V_src(s)]")
            ts = sorted(mc)
            m, s = np.array([mc[t] for t in ts]), np.array([sd[t] for t in ts])
            ax.plot(ts, m, color=MC_C, lw=2, label="Monte Carlo mean")
            ax.fill_between(ts, m - s, m + s, color=MC_C, alpha=0.15, lw=0)
            ax.set_title(NAMES[gap], fontsize=9.5, loc="left", color=INK)
            ax.set_xlabel("source step", fontsize=8.5, color=MUTED)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[0].set_ylabel("discounted return", fontsize=8.5, color=MUTED)
        axes[0].legend(fontsize=8, frameon=False)
        plt.tight_layout()
        out = os.path.join(a.root, "value_transfer_summary.png")
        fig.savefig(out)
        print(out)


if __name__ == "__main__":
    main()
