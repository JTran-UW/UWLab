# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""dynamics_gap on a vision task (real env): checks every pinned value after several resets.

usage: run_sif31.sh scripts/real_world_rl/test_dynamics_gap_env.py --expect {none,pinned,friction_error} <hydra overrides>
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="OmniReset-Ur5eRobotiq2f85-RelCartesianOSC-Vision-FlashSAC-WristSide-Sysid-Aux-RGB-Real2SimV4-ArmJoints-VisRand4s-v0")
parser.add_argument("--agent", default="flashsac_cfg_entry_point")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--resets", type=int, default=3)
parser.add_argument("--expect", choices=("none", "pinned"), required=True)
AppLauncher.add_app_launcher_args(parser)
if not any("--enable_cameras" in a.option_strings for a in parser._actions):
    parser.add_argument("--enable_cameras", action="store_true", default=False)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
import uwlab_tasks  # noqa: F401
from uwlab_tasks.utils.hydra import hydra_task_config


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    gap = env_cfg.events.dynamics_gap.params
    print(f"[test] dynamics_gap params: { {k: v for k, v in gap.items() if isinstance(v, float) and v >= 0} }")
    env = gym.make(args_cli.task, cfg=env_cfg)
    base = env.unwrapped
    term = base.action_manager._terms["arm"]
    robot, peg = base.scene["robot"], base.scene["insertive_object"]
    finger = robot.find_joints(["finger_joint"])[0]
    cfg_kp = torch.tensor(base.cfg.actions.arm.motion_stiffness, device=base.device, dtype=torch.float32)
    peg_masses = []
    for r in range(args_cli.resets):
        env.reset()
        for _ in range(3):
            env.step(torch.zeros(base.num_envs, base.action_manager.total_action_dim, device=base.device))
        kp_def, kp = term._kp_default, term._kp
        ratio = kp / kp_def
        peg_m = peg.data.body_mass.torch.sum(-1)
        stiff = robot.data.joint_stiffness.torch[:, finger].flatten()
        peg_masses.append(peg_m.clone())
        print(f"[test] reset {r}: kp_default {kp_def.tolist()} | per-env kp/kp_default in [{float(ratio.min()):.3f}, "
              f"{float(ratio.max()):.3f}] | peg mass {peg_m.tolist()} | finger stiffness {stiff.tolist()}")
        assert float(ratio.min()) >= 0.8 - 1e-4 and float(ratio.max()) <= 1.2 + 1e-4, "OSC DR must stay x U(0.8, 1.2)"
        if args_cli.expect == "pinned":
            want = cfg_kp.clone()
            want[:3] *= gap["osc_kp_xyz_scale"] if gap["osc_kp_xyz_scale"] > 0 else 1.0
            want[3:] *= gap["osc_kp_rpy_scale"] if gap["osc_kp_rpy_scale"] > 0 else 1.0
            assert torch.allclose(kp_def, want), f"kp_default {kp_def.tolist()} != {want.tolist()}"
            if gap["peg_mass"] > 0:
                assert torch.allclose(peg_m, torch.full_like(peg_m, gap["peg_mass"])), peg_m
            if gap["peg_friction"] > 0:
                import re

                import warp as wp
                from isaaclab_newton.physics.newton_manager import NewtonManager
                from newton import ShapeFlags

                model, solver = NewtonManager._model, NewtonManager._solver
                flags, mu = model.shape_flags.numpy(), model.shape_material_mu.numpy()
                g2s = solver.mjc_geom_to_newton_shape.numpy()
                gf = solver.mjw_model.geom_friction.numpy()
                pegs = [i for i, lab in enumerate(model.shape_label)
                        if re.search(r"/InsertiveObject/", lab) and int(flags[i]) & int(ShapeFlags.COLLIDE_SHAPES)]
                assert len(pegs) == base.num_envs, pegs
                geom_mu = [gf[w, gi, 0] if gf.ndim == 3 else gf[gi, 0]
                           for w in range(g2s.shape[0]) for gi in range(g2s.shape[1]) if g2s[w, gi] in pegs]
                print(f"[test]   peg collider mu: model {[round(float(mu[i]), 4) for i in pegs]} solver {[round(float(x), 4) for x in geom_mu]}")
                assert all(abs(mu[i] - gap["peg_friction"]) < 1e-6 for i in pegs), "peg collider mu not pinned"
                assert len(geom_mu) == base.num_envs and all(abs(x - gap["peg_friction"]) < 1e-6 for x in geom_mu), geom_mu
            if gap["gripper_stiffness_scale"] > 0:
                assert torch.unique(stiff).numel() == 1, f"finger stiffness not pinned: {stiff.tolist()}"
        else:
            assert torch.allclose(kp_def, cfg_kp), f"no knobs but kp_default {kp_def.tolist()} != cfg {cfg_kp.tolist()}"
    if args_cli.expect == "none":
        # mass DR is mode="startup": one draw per env, kept across resets
        assert torch.unique(peg_masses[0]).numel() > 1, "no knobs: peg masses should follow the per-env startup DR"
    print(f"[test] PASS expect={args_cli.expect} over {args_cli.resets} resets x {base.num_envs} envs")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
