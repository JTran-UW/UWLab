# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Audit a real-world RL run directory (sim or real) from its files alone: queue consistency, actor/policy alignment,
executed actions, labels, and the learner's update count / LR schedule.

    python check_run.py --root <run root>
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import protocol  # noqa: E402


def cosine(step: int, init: float, peak: float, end: float, warmup: int, decay: int) -> float:
    if warmup and step < warmup:
        return init + (peak - init) * step / warmup
    frac = min(max(step - warmup, 0) / max(decay - warmup, 1), 1.0)
    return end + 0.5 * (peak - end) * (1 + math.cos(math.pi * frac))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--mean_atol", type=float, default=0.0,
                   help="Tolerance for the recomputed policy mean (0 = bitwise; only same torch build + threads).")
    a = p.parse_args()
    with open(os.path.join(a.root, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    torch.set_num_threads(cfg["actor"].get("torch_threads", 4))  # CPU kernels round differently by thread count
    lag, n_cfg = cfg["actor"].get("max_lag", 0), cfg["actor"]["max_episodes"]
    n = 0
    while os.path.exists(protocol.episode_path(a.root, n)):
        n += 1
    assert n == n_cfg, f"{n} episodes on disk, config says {n_cfg}"
    policies = {}
    tot, steps, succ, ends, versions = 0, {"aligned": 0, "action": 0, "prev_action": 0}, 0, {}, []
    for i in range(n):
        ep = protocol.read_episode(a.root, i)
        T = ep["action"].shape[0]
        lab = protocol.read_label(a.root, i, T)
        v = int(ep["policy_version"])
        versions.append(v)
        assert v >= i - lag, f"episode {i} used policy v{v} (lag limit {lag})"
        if v not in policies:
            policies[v] = torch.jit.load(protocol.policy_path(a.root, v)).eval()
        pol = policies[v]
        with torch.no_grad():
            for t in range(T):
                img, st = torch.from_numpy(ep["image"][t:t + 1]), torch.from_numpy(ep["state"][t:t + 1])
                mean, _ = pol.mean_and_std(img, st)
                err = float((mean[0] - torch.from_numpy(ep["policy_mean"][t])).abs().max())
                assert err <= a.mean_atol, f"ep {i} t {t}: obs/policy misaligned (max diff {err:.2e})"
                steps["aligned"] += 1
                if "info_action_env" in ep:
                    want = (pol.to_env(torch.from_numpy(ep["action"][t:t + 1]).clamp(-1, 1))[0]).numpy()
                    assert np.allclose(ep["info_action_env"][t], want, rtol=1e-6, atol=1e-6), (i, t)
                    steps["action"] += 1
                    if t < T - 1:
                        assert np.allclose(ep["state"][t + 1][:7], ep["info_action_env"][t], rtol=1e-6, atol=1e-6), (i, t)
                        steps["prev_action"] += 1
        if "info_oracle_reward" in ep and str(lab["source"]) == "OracleLabeler":
            assert np.array_equal(lab["reward"], ep["info_oracle_reward"].astype(np.float32)), i
        tot += T
        succ += int(lab["success"].any())
        ends[str(ep["end_reason"])] = ends.get(str(ep["end_reason"]), 0) + 1
    print(f"[check] {n} episodes, {tot} transitions, success_once {succ}/{n}, end reasons {ends}")
    print(f"[check] policy versions used {versions} (lag <= {lag}); steps checked {steps}")

    ckpts = sorted(glob.glob(os.path.join(a.root, "learner", "model_*.pt")), key=lambda q: int(q.split("_")[-1][:-3]))
    ck = torch.load(ckpts[-1], map_location="cpu", weights_only=False)
    utd = cfg["learner"].get("utd", 1.0)
    assert ck["infos"]["episodes"] == n and ck["infos"]["transitions"] == tot, ck["infos"]
    assert ck["update_step"] == int(round(utd * tot)), (ck["update_step"], tot)
    with open(os.path.join(a.root, "learner", "learner_cfg.yaml")) as f:
        lcfg = yaml.safe_load(f)
    with open(lcfg["args"]["agent_yaml"]) as f:
        agent = yaml.unsafe_load(f)
    for key, value in lcfg["overrides"].items():  # same dotted overrides the learner applied
        node = agent
        for part in key.split(".")[:-1]:
            node = node[part]
        node[key.split(".")[-1]] = value
    alg = agent["algorithm"]
    k, ka = ck["update_step"], (ck["update_step"] + alg["actor_update_period"] - 1) // alg["actor_update_period"]
    f = lambda s: cosine(s, alg["learning_rate_init"], alg["learning_rate_peak"], alg["learning_rate_end"],  # noqa: E731
                         alg["learning_rate_warmup_steps"], alg["learning_rate_decay_steps"])
    peak = alg["learning_rate_peak"]
    want = {"critic": f(k), "actor": f(ka) * alg["actor_learning_rate"] / peak,
            "temperature": f(ka) * alg["temperature_learning_rate"] / peak}
    for name, w in want.items():
        got = ck[f"{name}_optimizer_state_dict"]["param_groups"][0]["lr"]
        assert abs(got - w) <= 1e-9 * w, (name, got, w)
    pols = sorted(q for q in os.listdir(os.path.join(a.root, "policies")) if q.endswith(".pt"))
    assert pols[-1] == f"policy_{n:06d}.pt", pols[-3:]
    print(f"[check] learner {os.path.basename(ckpts[-1])}: update_step {k} = utd {utd} x {tot}; LRs critic "
          f"{want['critic']:.3g} actor {want['actor']:.3g} temp {want['temperature']:.3g} == recipe cosine; "
          f"published v0..v{n}")
    print("[check] PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
