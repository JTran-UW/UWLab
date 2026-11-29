# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The OmniReset sparse task's non-success reward terms, recomputed from what the actor records (numpy only).

Isaac Lab sums weight x term x step_dt per step (mdp/rewards.py + rl_state_cfg.RewardsCfg):
  action_magnitude  -1e-4 x clamp(sum a^2, 0, 1e4)              a = env-unit action (action_manager.action)
  action_rate       -1e-3 x clamp(sum (a - a_prev)^2, 0, 1e4)   a_prev = 0 on an episode's first step
  joint_vel         -1e-2 x clamp(sum qd_arm^2, 0, 1e4)         6 arm joint velocities after the step
  abnormal_robot    -100 on a terminated (safety-stopped) episode's last step
"""

from __future__ import annotations

import numpy as np

STEP_DT = 0.1
W_ACTION, W_RATE, W_JOINT_VEL, W_ABNORMAL = -1e-4, -1e-3, -1e-2, -100.0


def sim_penalties(ep: dict, dt: float = STEP_DT) -> np.ndarray:
    a = np.asarray(ep["info_action_env"], dtype=np.float64)
    qd = np.asarray(ep["info_qd"], dtype=np.float64)
    prev = np.concatenate([np.zeros_like(a[:1]), a[:-1]], axis=0)
    terms = (W_ACTION * np.clip(np.square(a).sum(1), 0, 1e4)
             + W_RATE * np.clip(np.square(a - prev).sum(1), 0, 1e4)
             + W_JOINT_VEL * np.clip(np.square(qd).sum(1), 0, 1e4))
    if str(ep.get("end_reason", "")) == "terminated":
        terms[-1] += W_ABNORMAL
    return (terms * dt).astype(np.float32)
