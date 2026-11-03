"""Real2SimV4-ArmJoints task check (real env): vision_state is 19-D = prev_actions 7 | arm joint_pos 6 | EE pose 6, the
joint slice equals the robot's 6 arm joints (ARM_JOINT_NAMES order) while the expert moves the arm, and the expert's own
policy group keeps the full joint state.

usage: run_in_sif.sh scripts/reinforcement_learning/flashsac/test_armjoints_obs_env.py --num_envs 16 --enable_cameras
    --checkpoint <ppo ckpt> <hydra overrides>
"""
import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="OmniReset-Ur5eRobotiq2f85-RelCartesianOSC-Vision-FlashSAC-WristSide-Sysid-Aux-RGB-Real2SimV4-ArmJoints-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=60)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--agent", type=str, default="flashsac_cfg_entry_point")
AppLauncher.add_app_launcher_args(parser)
if not any("--enable_cameras" in a.option_strings for a in parser._actions):
    parser.add_argument("--enable_cameras", action="store_true", default=False)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
import uwlab_tasks  # noqa: E402, F401
from isaaclab_flashsac.wrapper import FlashSACVecEnvWrapper  # noqa: E402
from uwlab_rl.flashsac import make_flashsac_env  # noqa: E402
from uwlab_rl.flashsac.expert_envs import load_expert_policy, to_policy_space  # noqa: E402
from uwlab_assets.robots.ur5e_robotiq_gripper.kinematics import ARM_JOINT_NAMES  # noqa: E402
from uwlab_tasks.utils.hydra import hydra_task_config  # noqa: E402

failures = []


def require(cond, msg):
    if not cond:
        failures.append(msg)
        print(f"FAIL {msg}", flush=True)


def _t(x):
    return x.torch if hasattr(x, "torch") else x


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env = make_flashsac_env(gym.make(args_cli.task, cfg=env_cfg), FlashSACVecEnvWrapper, agent_cfg.clip_actions,
                            agent_cfg.action_bound, agent_cfg.action_bound_scale)
    base, dev = env.unwrapped, env.unwrapped.device
    om, robot = base.observation_manager, base.scene["robot"]
    names, dims = om.active_terms["vision_state"], [tuple(d) for d in om.group_obs_term_dim["vision_state"]]
    print(f"[test] vision_state terms {list(zip(names, dims))}", flush=True)
    require(names == ["prev_actions", "joint_pos", "end_effector_pose"], f"terms {names}")
    require(dims == [(7,), (6,), (6,)], f"dims {dims}")
    arm_ids = [robot.joint_names.index(n) for n in ARM_JOINT_NAMES]
    print(f"[test] arm joints {ARM_JOINT_NAMES} -> robot ids {arm_ids}; robot joints {robot.joint_names}", flush=True)
    pol_dim = om.group_obs_dim["policy"]
    print(f"[test] expert policy group dim {pol_dim}", flush=True)
    expert = load_expert_policy(env, args_cli.task, "rsl_rl_cfg_entry_point", args_cli.checkpoint, dev)
    obs = env.get_observations()
    worst, moved = 0.0, 0.0
    q0 = _t(robot.data.joint_pos)[:, arm_ids].clone()
    with torch.no_grad():
        for t in range(args_cli.steps):
            obs, _, _, _ = env.step(to_policy_space(expert(obs.select("policy")), env.action_scale, env.action_bias))
            vs = obs["vision_state"]
            require(vs.shape[-1] == 19, f"step {t}: vision_state dim {vs.shape[-1]}")
            q = _t(robot.data.joint_pos)[:, arm_ids]
            worst = max(worst, (vs[:, 7:13] - q.clamp(-6.3, 6.3)).abs().max().item())
            moved = max(moved, (q - q0).abs().max().item())
    print(f"[test] max |vision_state[7:13] - robot arm joints| over {args_cli.steps} steps: {worst:.2e}; arm moved up to {moved:.2f} rad", flush=True)
    require(worst < 1e-5, "joint slice != robot arm joints")
    require(moved > 0.05, "arm did not move: the comparison is vacuous")
    print("ALL PASS" if not failures else f"{len(failures)} FAILURES", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
