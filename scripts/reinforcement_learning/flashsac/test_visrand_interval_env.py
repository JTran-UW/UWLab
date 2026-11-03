"""Visual-randomization timing check (real env): over --steps env steps, record at which steps env 0's Newton shape
colours and side-camera world pose change, and that a forced reset of env 1 re-draws them. Expected changes for env 0:
--expect every4s -> steps where sim time crosses a multiple of 4 s; perstep -> every step; reset -> none mid-episode.

usage: run_in_sif.sh scripts/reinforcement_learning/flashsac/test_visrand_interval_env.py --task <...ArmJoints[-VisRand4s|-VisRandPerStep]-v0>
    --expect {every4s,perstep,reset} --num_envs 8 --enable_cameras --checkpoint <ppo ckpt> <hydra overrides>
"""
import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--expect", type=str, required=True, choices=["every4s", "perstep", "reset"])
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--steps", type=int, default=100)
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
import warp as wp  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
import uwlab_tasks  # noqa: E402, F401
from isaaclab_flashsac.wrapper import FlashSACVecEnvWrapper  # noqa: E402
from isaaclab_newton.physics.newton_manager import NewtonManager  # noqa: E402
from uwlab_rl.flashsac import make_flashsac_env  # noqa: E402
from uwlab_rl.flashsac.expert_envs import load_expert_policy, to_policy_space  # noqa: E402
from uwlab_tasks.utils.hydra import hydra_task_config  # noqa: E402


def _t(x):
    return x.torch if hasattr(x, "torch") else x


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env = make_flashsac_env(gym.make(args_cli.task, cfg=env_cfg), FlashSACVecEnvWrapper, agent_cfg.clip_actions,
                            agent_cfg.action_bound, agent_cfg.action_bound_scale)
    base, dev = env.unwrapped, env.unwrapped.device
    expert = load_expert_policy(env, args_cli.task, "rsl_rl_cfg_entry_point", args_cli.checkpoint, dev)
    term = base.event_manager.get_term_cfg("matched_appearance").func
    shapes = {}
    for name, writer, spec, b in term.bindings or []:
        shapes[name] = writer._shapes
    side = base.scene.sensors["side_camera"]
    step_dt = base.step_dt
    print(f"[test] task {args_cli.task} step_dt {step_dt:.3f}s; interval terms "
          f"{[n for n in base.event_manager.active_terms.get('interval', []) if 'interval' in n]}", flush=True)

    def snap(e):
        col = wp.to_torch(NewtonManager.get_model().shape_color)
        groups = term.bindings
        c = torch.cat([col[w._shapes[e]].flatten() for _, w, _, _ in groups]) if groups else col.flatten()
        return c.clone(), _t(side.data.pos_w)[e].clone()

    obs = env.get_observations()
    with torch.no_grad():
        obs, _, _, _ = env.step(to_policy_space(expert(obs.select("policy")), env.action_scale, env.action_bias))
        prev0, prev1 = snap(0), snap(1)
        col_changes, cam_changes, env1_reset_changed = [], [], None
        for t in range(1, args_cli.steps):
            if t == 50:
                base.episode_length_buf[1] = int(base.max_episode_length)  # env 1 resets during this step
            ep0 = int(base.episode_length_buf[0])
            obs, _, dones, _ = env.step(to_policy_space(expert(obs.select("policy")), env.action_scale, env.action_bias))
            cur0, cur1 = snap(0), snap(1)
            if bool(dones[0]):
                print(f"[test] env 0 reset at step {t}; stopping the mid-episode check", flush=True)
                break
            if not torch.equal(cur0[0], prev0[0]):
                col_changes.append(t)
            if not torch.equal(cur0[1], prev0[1]):
                cam_changes.append(t)
            if t == 50:
                env1_reset_changed = (not torch.equal(cur1[0], prev1[0]), bool(dones[1]))
            prev0, prev1 = cur0, cur1
    T = t
    # interval events fire on the step whose sim time crosses each multiple of the interval
    k = round(4.0 / step_dt)
    expect = {"every4s": [s for s in range(1, T + 1) if s % k == 0], "perstep": list(range(1, T + 1)), "reset": []}[args_cli.expect]
    print(f"[test] env 0 colour changes at steps {col_changes[:12]}{'...' if len(col_changes) > 12 else ''} (n={len(col_changes)})", flush=True)
    print(f"[test] env 0 side-camera pose changes at steps {cam_changes[:12]}{'...' if len(cam_changes) > 12 else ''} (n={len(cam_changes)})", flush=True)
    print(f"[test] expected ({args_cli.expect}) {expect[:12]}{'...' if len(expect) > 12 else ''} (n={len(expect)})", flush=True)
    print(f"[test] env 1 forced reset at step 50: (colours changed, done) = {env1_reset_changed}", flush=True)
    ok = col_changes == expect and cam_changes == expect and env1_reset_changed == (True, True)
    print("ALL PASS" if ok else "FAIL", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
