# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SimEnv fidelity on the training task (Isaac): actions, obs, rewards and episode boundaries vs the env internals.

usage: run_sif31.sh scripts/real_world_rl/test_sim_env.py --policy <policy_*.pt> --config <exp>.yaml [--episodes 2]
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from envs.base import make_env  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--episodes", type=int, default=2)
    a = p.parse_args()
    with open(a.config) as f:
        env_cfg = yaml.safe_load(f)["actor"]["env"]
    env = make_env(env_cfg)
    base = env.base
    pol = torch.jit.load(a.policy).eval()
    torch.manual_seed(0)
    gap = env_cfg.get("overrides", [])
    kp = base.action_manager._terms["arm"]._kp_default.tolist()
    print(f"[test] task {env_cfg['task']}: image {env.image_shape} state {env.state_dim} action {env.action_dim} "
          f"max_steps {env.max_steps}; OSC kp_default {kp}; gap overrides {[g for g in gap if 'dynamics_gap' in g]}")
    if any("osc_kp_xyz_scale=1.5" in g for g in gap):
        assert abs(kp[0] - 1500.0) < 1e-3 and abs(kp[3] - 75.0) < 1e-3, kp
    checks = {"action": 0, "prev_action_obs": 0, "reward_structure": 0, "steps": 0}
    obs = env.reset()
    for e in range(a.episodes):
        assert obs["image"].dtype == np.uint8 and obs["image"].shape == env.image_shape
        assert obs["state"].dtype == np.float32 and obs["state"].shape == (env.state_dim,)
        rewards, successes = [], []
        for t in range(env.max_steps + 5):
            with torch.no_grad():
                act, act_env = pol.act(torch.from_numpy(obs["image"])[None], torch.from_numpy(obs["state"])[None])
            res = env.step(act[0].numpy())
            want = env.action_bias + env.action_scale * np.clip(act[0].numpy(), -1.0, 1.0)
            assert np.allclose(res.info["action_env"], want, rtol=1e-6, atol=1e-6), (res.info["action_env"], want)
            assert np.allclose(res.info["action_env"], act_env[0].numpy(), rtol=1e-6, atol=1e-6)
            checks["action"] += 1
            if not res.done:
                # the next obs' prev_actions term (vision_state[:7]) is the action just executed, in env units
                assert np.allclose(res.obs["state"][:7], res.info["action_env"], rtol=1e-6, atol=1e-6), \
                    (res.obs["state"][:7], res.info["action_env"])
                checks["prev_action_obs"] += 1
            r, s = res.info["oracle_reward"], res.info["oracle_success"]
            # sparse reward: success_reward 1.0 x dt = 0.1 when seated, plus small negative penalties
            assert (r <= 1e-6) if not s else (0.0 < r <= 0.1 + 1e-6), (t, r, s)
            checks["reward_structure"] += 1
            rewards.append(r)
            successes.append(s)
            checks["steps"] += 1
            obs = res.obs
            if res.done:
                break
        assert res.done, "episode did not end within max_steps"
        T = t + 1
        final = res.obs
        nxt = env.reset()
        assert int(base.episode_length_buf[0]) == 0, "reset() after done must continue from the auto-reset"
        if res.end_reason == "timeout":
            assert T == env.max_steps, (T, env.max_steps)
            assert not np.array_equal(final["image"], nxt["image"]), "final obs should be the pre-reset frame"
        print(f"[test] episode {e}: T {T} {res.end_reason}, return {sum(rewards):.3f}, success steps {sum(successes)}, "
              f"final-obs != next-reset-obs: {not np.array_equal(final['state'], nxt['state'])}", flush=True)
        obs = nxt
    print(f"[test] PASS {checks}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
