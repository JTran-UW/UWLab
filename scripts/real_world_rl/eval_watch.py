# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate a sim run's learner checkpoints as they appear (deterministic eval_success.py, live policy).

Episode 0 is the init checkpoint; every ``--every`` episodes the learner's model_<N>.pt. Each is evaluated under the
actor's env overrides (the gap); ``--no_gap_at`` episodes are also evaluated with the dynamics_gap overrides removed.
If the actor pins its resets (reset_from_reset_states overrides), every checkpoint is also evaluated on the full reset
distribution under the gap ("widegap"), and the no-gap evals use the full distribution too.

    python eval_watch.py --config <run root>/config.yaml --every 100 [--gpu 1]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
AGENT = ["agent.algorithm.encoder_num_cameras=2", "agent.algorithm.encoder_width=0.55", "agent.algorithm.aux_group=''",
         "agent.algorithm.policy_ema=0.0"]


def wait_stable(path: str, poll: float) -> None:
    last = -1
    while True:
        size = os.path.getsize(path) if os.path.exists(path) else -1
        if size > 0 and size == last:
            return
        last = size
        time.sleep(poll)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--no_gap_at", type=int, nargs="*", default=None, help="Episodes also evaluated without the gap "
                                                                             "(default: first and last).")
    p.add_argument("--gpu", default=None)
    p.add_argument("--num_envs", type=int, default=128)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--poll", type=float, default=30.0)
    a = p.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    root, env_cfg = cfg["root"], cfg["actor"]["env"]
    n_max = cfg["actor"]["max_episodes"]
    no_gap = set(a.no_gap_at if a.no_gap_at is not None else [0, n_max])
    runtime = list(cfg["runtimes"][cfg["learner"]["runtime"]])
    out_dir = os.path.join(root, "evals")
    os.makedirs(out_dir, exist_ok=True)
    env = {**os.environ, **({"CUDA_VISIBLE_DEVICES": str(a.gpu)} if a.gpu is not None else {})}
    gap = list(env_cfg.get("overrides", []))
    wide = [o for o in gap if "reset_from_reset_states" not in o]
    plain = [o for o in wide if "dynamics_gap" not in o]
    tags = [("gap", gap)] + ([("widegap", wide)] if wide != gap else [])
    for n in range(0, n_max + 1, a.every):
        ckpt = os.path.join(REPO, cfg["learner"]["init_checkpoint"]) if n == 0 else os.path.join(root, "learner", f"model_{n}.pt")
        if n:
            wait_stable(ckpt, a.poll)
        for tag, overrides in tags + ([("nogap", plain)] if n in no_gap else []):
            out = os.path.join(out_dir, f"ep{n:05d}_{tag}.json")
            if os.path.exists(out):
                continue
            cmd = runtime + ["scripts/reinforcement_learning/flashsac/eval_success.py", "--task", env_cfg["task"],
                             "--checkpoint", ckpt, "--out", out, "--num_envs", str(a.num_envs), "--rounds",
                             str(a.rounds), "--seed", "7", "--visualizer", "none", *overrides, *AGENT]
            t0 = time.time()
            r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
            if r.returncode != 0 or not os.path.exists(out):
                print(f"[eval_watch] episode {n} {tag}: FAILED ({r.returncode})\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}",
                      flush=True)
                return 1
            res = json.load(open(out))["overall"]
            print(f"[eval_watch] episode {n} {tag}: success {res['success']:.3f} +- {res['ci95']:.3f} "
                  f"(n={res['n']}, {time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
