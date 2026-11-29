# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check labelers/penalties.py against the simulator: 0.1 x success + sim_penalties(recorded action, joint velocity)
must equal the env's own reward on every step (random actions, so the penalty terms are large).

The last step of each episode is left out: the sim backend reads joint velocities after the auto-reset there.

    bash run_sif31.sh scripts/real_world_rl/test_penalties_sim.py --task <vision task> [hydra overrides]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--episodes", type=int, default=2)
    a, overrides = p.parse_known_args()
    from envs.sim import SimEnv
    from labelers.penalties import sim_penalties

    env = SimEnv(a.task, overrides)
    rng = np.random.default_rng(0)
    errs, n_checked, n_success, scale = [], 0, 0, []
    for _ in range(a.episodes):
        env.reset()
        infos, end = [], None
        while True:
            res = env.step(rng.uniform(-1, 1, env.action_dim).astype(np.float32))
            infos.append(res.info)
            if res.done:
                end = res.end_reason
                break
        ep = {k: np.stack([np.asarray(i[k]) for i in infos]) for k in ("action_env", "qd")}
        ep = {"info_action_env": ep["action_env"], "info_qd": ep["qd"], "end_reason": end}
        pred = 0.1 * np.array([i["oracle_success"] for i in infos], float) + sim_penalties(ep)
        oracle = np.array([i["oracle_reward"] for i in infos])
        keep = slice(0, len(infos) - 1)
        errs.append(np.abs(pred[keep] - oracle[keep]))
        n_checked += len(infos) - 1
        n_success += int(np.sum([i["oracle_success"] for i in infos]))
        scale.append(np.abs(oracle[keep]))
        print(f"[penalties] episode: {len(infos)} steps ({end}), oracle reward sum {oracle.sum():.3f}, "
              f"max |pred - oracle| {errs[-1].max():.2e}", flush=True)
    err, sc = np.concatenate(errs), np.concatenate(scale)
    ok = err.max() < 1e-4
    print(f"[penalties] {n_checked} steps checked: max |pred - oracle| {err.max():.2e} (oracle |r| median "
          f"{np.median(sc):.3f}, max {sc.max():.3f}); success steps {n_success} -> {'PASS' if ok else 'FAIL'}", flush=True)
    env.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
