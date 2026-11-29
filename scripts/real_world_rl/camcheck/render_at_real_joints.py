# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Render the policy cameras with the sim robot posed at recorded real joint angles (sim/real camera check).

    bash run_sif31.sh scripts/real_world_rl/camcheck/render_at_real_joints.py --task <vision task> --frames <npz> \
        --out <npz> [--res 64] [hydra overrides]

<frames>: q (N, 6) arm joints, grip_closed (N,). Camera jitter events are disabled, the robot root is placed at the
calibration's mean offset (side camera at its fitted real pose relative to the robot), peg and hole moved out of view.
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--frames", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--res", type=int, default=64)
parser.add_argument("--root_offset", type=float, nargs=3, default=(0.0, -0.0386, 0.0002))
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(headless=True, enable_cameras=True).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.utils.math as mu  # noqa: E402

import uwlab_tasks  # noqa: F401, E402
from uwlab_tasks.utils.hydra import hydra_task_config  # noqa: E402

ARM = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
MIMIC = (("finger_joint", 1), ("right_outer_knuckle_joint", 1), ("right_inner_knuckle_joint", -1),
         ("left_inner_knuckle_joint", 1), ("right_inner_finger_knuckle_joint", -1), ("left_inner_finger_knuckle_joint", -1))


def t(a):
    return a.torch if hasattr(a, "torch") else a


@hydra_task_config(args.task, "flashsac_cfg_entry_point")
def main(cfg, agent_cfg):
    fr = np.load(args.frames)
    n = len(fr["q"])
    cfg.scene.num_envs = n
    if args.res != 64:
        for name in ("side_camera", "wrist_camera"):
            cam = getattr(cfg.scene, name)
            cam.width = cam.height = args.res
    off = [k for k in vars(cfg.events) if "camera" in k and getattr(cfg.events, k) is not None]
    for k in off:
        setattr(cfg.events, k, None)
    print(f"[cam] disabled events: {off}", flush=True)
    env = gym.make(args.task, cfg=cfg).unwrapped
    env.reset()
    robot = env.scene["robot"]
    names = list(robot.joint_names)
    dev = env.device
    root = t(robot.data.root_pose_w).clone() if hasattr(robot.data, "root_pose_w") else torch.cat(
        [t(robot.data.root_pos_w), t(robot.data.root_quat_w)], -1).clone()
    root[:, :3] = env.scene.env_origins + torch.tensor(args.root_offset, device=dev)
    print(f"[cam] root quat env0 {root[0, 3:].cpu().numpy().round(5).tolist()}", flush=True)
    for obj in ("insertive_object", "receptive_object"):
        if obj in env.scene.keys():
            a = env.scene[obj]
            p = t(a.data.root_pose_w).clone() if hasattr(a.data, "root_pose_w") else torch.cat(
                [t(a.data.root_pos_w), t(a.data.root_quat_w)], -1).clone()
            p[:, 2] -= 5.0
            a.write_root_pose_to_sim(p)
    q = t(robot.data.joint_pos).clone()
    arm = [names.index(j) for j in ARM]
    q[:, arm] = torch.tensor(fr["q"], device=dev, dtype=q.dtype)
    for i in range(n):
        g = 0.785398 if bool(fr["grip_closed"][i]) else 0.0
        for jn, sgn in MIMIC:
            q[i, names.index(jn)] = sgn * g
    for _ in range(3):
        robot.write_root_pose_to_sim(root)
        robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(env.physics_dt)
    robot.write_root_pose_to_sim(root)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    env.scene.write_data_to_sim()
    env.scene.update(env.physics_dt)
    env.sim.render()
    env.scene.update(env.physics_dt)
    err = (t(robot.data.joint_pos)[:, arm] - torch.tensor(fr["q"], device=dev)).abs().max().item()
    out = {"q_err_max_rad": err}
    for name in ("side_camera", "wrist_camera"):
        cam = env.scene.sensors[name]
        out[name] = t(cam.data.output["rgb"])[..., :3].to(torch.uint8).cpu().numpy()
        rp, rq = mu.subtract_frame_transforms(t(robot.data.root_pos_w)[:1], t(robot.data.root_quat_w)[:1],
                                              t(cam.data.pos_w)[:1], t(cam.data.quat_w_ros)[:1])
        out[f"{name}_pos_in_root"], out[f"{name}_quat_ros_in_root"] = rp[0].cpu().numpy(), rq[0].cpu().numpy()
        out[f"{name}_K"] = t(cam.data.intrinsic_matrices)[0].cpu().numpy()
        print(f"[cam] {name}: pos in robot root {rp[0].cpu().numpy().round(4).tolist()} quat_ros {rq[0].cpu().numpy().round(5).tolist()} "
              f"fx {out[f'{name}_K'][0, 0]:.2f}", flush=True)
    print(f"[cam] posed arm joint error max {err:.2e} rad", flush=True)
    np.savez(args.out, **out)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
