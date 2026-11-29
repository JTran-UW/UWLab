"""Compare 1-env finetune logs: success per 25 episodes, mean over the first N, episodes to rolling-25 >= 0.8.

    python compare_runs.py [--n 150] name=log [name=log ...]
"""
import argparse, re
import numpy as np


def parse(path):
    s = open(path, errors="ignore").read()
    sr = np.array([float(x) for x in re.findall(r"end_of_episode_success_rate: ([0-9.]+)", s)])
    cl = [float(x) for x in re.findall(r"Mean critic loss: *([-0-9.]+)", s)]
    cfg = re.findall(r"\[finetune\] (.*)", s)
    extra = re.findall(r"\[FlashSACRGB\] (critic_backup.*)", s)
    err = len(re.findall(r"Traceback|Error executing", s))
    return sr, cl, (cfg[0] if cfg else ""), (extra[0][:70] if extra else ""), err


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=150)
    p.add_argument("runs", nargs="+")
    a = p.parse_args()
    W = 25
    hdr = " ".join(f"{i:>4d}+" for i in range(0, a.n, W))
    print(f"{'run':28s} {'eps':>4s} | {hdr} | mean0-{a.n-1:<3d} to0.8 | critic")
    for spec in a.runs:
        name, path = spec.split("=", 1)
        try:
            sr, cl, cfg, extra, err = parse(path)
        except FileNotFoundError:
            print(f"{name:28s}  (no log)"); continue
        wins = " ".join(f"{sr[i:i+W].mean():5.2f}" if len(sr[i:i+W]) else "    -" for i in range(0, a.n, W))
        m = sr[: a.n].mean() if len(sr) else float("nan")
        roll = np.convolve(sr, np.ones(W) / W, mode="valid") if len(sr) >= W else np.array([])
        hit = int(np.argmax(roll >= 0.8)) + W if (roll >= 0.8).any() else None
        c = f"{np.mean(cl[-25:]):.2f}" if cl else "-"
        flag = f" ERR{err}" if err else ""
        print(f"{name:28s} {len(sr):4d} | {wins} | {m:9.3f} {str(hit):>5s} | {c}{flag}")
    print()
    for spec in a.runs:
        name, path = spec.split("=", 1)
        try:
            _, _, cfg, extra, _ = parse(path)
            print(f"  {name}: {cfg} {extra}")
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()
