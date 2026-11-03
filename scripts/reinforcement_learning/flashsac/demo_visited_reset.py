"""Visual check of resetting to visited states: the state PPO expert drives every env for one episode while every
step's scene state goes into a VisitedStateBuffer; 3 states sampled from a successful episode are then written into 3 other envs through the reset event's
own _reset_to and rendered immediately (no physics step). Writes the env-0 trajectory video, a side-by-side sheet
(trajectory frame at the source step | post-reset still), and the per-leaf read-back error of each written state.

usage: run_in_sif.sh scripts/reinforcement_learning/flashsac/demo_visited_reset.py --task <task> --num_envs 4 \
    --enable_cameras --checkpoint <ppo ckpt> --out <dir> <hydra overrides>
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--seed", type=int, default=3)
parser.add_argument("--sample_seed", type=int, default=0)
parser.add_argument("--agent", type=str, default="flashsac_cfg_entry_point")
AppLauncher.add_app_launcher_args(parser)
if not any("--enable_cameras" in a.option_strings for a in parser._actions):
    parser.add_argument("--enable_cameras", action="store_true", default=False)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import imageio.v2 as iio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab_tasks  # noqa: E402, F401
import uwlab_tasks  # noqa: E402, F401
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab_flashsac.wrapper import FlashSACVecEnvWrapper  # noqa: E402
from uwlab_rl.flashsac import make_flashsac_env  # noqa: E402
from uwlab_rl.flashsac.expert_envs import load_expert_policy, to_policy_space  # noqa: E402
from uwlab_tasks.manager_based.manipulation.omnireset.mdp.visited_states import (  # noqa: E402
    VisitedStateBuffer, get_path, leaf_paths)
from uwlab_tasks.utils.hydra import hydra_task_config  # noqa: E402

OV_W, OV_H = 800, 450
try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
except OSError:  # no DejaVu inside the container
    FONT = ImageFont.load_default(size=18)


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def label(img: np.ndarray, text: str) -> np.ndarray:
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 28], fill=(0, 0, 0))
    d.text((8, 4), text, fill=(255, 255, 0), font=FONT)
    return np.asarray(im)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.scene.overview_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/overview_camera", update_period=0, height=OV_H, width=OV_W,
        offset=CameraCfg.OffsetCfg(pos=(1.0770121, -0.1679045, 0.4486344), rot=(0.46613815, 0.25072644, 0.47107948, 0.70564552),
                                   convention="opengl"),
        data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=20.1),
        renderer_cfg=(env_cfg.scene.front_camera or env_cfg.scene.wrist_camera).renderer_cfg,
    )
    env = make_flashsac_env(gym.make(args_cli.task, cfg=env_cfg), FlashSACVecEnvWrapper, agent_cfg.clip_actions,
                            agent_cfg.action_bound, agent_cfg.action_bound_scale)
    base = env.unwrapped
    dev = base.device
    expert = load_expert_policy(env, args_cli.task, "rsl_rl_cfg_entry_point", args_cli.checkpoint, dev)
    term = base.event_manager.get_term_cfg("reset_from_reset_states").func
    overview = base.scene.sensors["overview_camera"]
    origins = base.scene.env_origins
    eye, target = torch.tensor([1.75, 0.0, 0.62], device=dev), torch.tensor([0.35, 0.0, 0.05], device=dev)
    overview.set_world_poses_from_view(origins + eye, origins + target)
    cams = [overview] + [base.scene.sensors[k] for k in ("side_camera", "wrist_camera") if k in base.scene.sensors]

    def refresh():  # render the current sim state without stepping physics (as eval_video's --replay_states)
        base.sim.forward()
        base.scene.update(0.0)
        base.sim.render()
        for c in cams:
            c.update(base.physics_dt, force_recompute=True)

    def frame(env_id: int) -> np.ndarray:
        return _t(overview.data.output["rgb"])[env_id, ..., :3].to(torch.uint8).cpu().numpy()

    # the leaves the reset datasets hold (exactly what _reset_to writes), read from the live scene
    paths = leaf_paths(term.datasets[0]["initial_state"])
    def scene_state() -> dict:
        full = base.scene.get_state(is_relative=True)
        out = {}
        for p in paths:
            node = out
            for k in p[:-1]:
                node = node.setdefault(k, {})
            node[p[-1]] = _t(get_path(full, p)).clone()
        return out
    print(f"[demo] state leaves: {paths}", flush=True)
    buf = VisitedStateBuffer(base.num_envs * int(base.max_episode_length), scene_state(), dev)

    obs = env.get_observations()
    for _ in range(5):
        refresh()
    N, horizon = base.num_envs, int(base.max_episode_length)
    cmd = base.command_manager.get_term("task_command")
    env_ids = torch.arange(N, device=dev)
    live = torch.ones(N, dtype=torch.bool, device=dev)  # until each env's first episode ends
    ep_len = torch.zeros(N, dtype=torch.long)
    first_succ = torch.full((N,), -1, dtype=torch.long)
    frames = []  # frames[t]: (N, H, W, 3) overview of every env at step t
    with torch.no_grad():
        for t in range(horizon):
            frames.append(_t(overview.data.output["rgb"])[..., :3].to(torch.uint8).cpu().numpy())
            buf.push(scene_state(), live, env_ids=env_ids, steps=torch.full((N,), t, device=dev))
            ep_len[live.cpu()] = t + 1
            act = to_policy_space(expert(obs.select("policy")), env.action_scale, env.action_bias)
            obs, _, dones, _ = env.step(act)
            aligned = (cmd.orientation_aligned & cmd.position_aligned & live & ~dones.bool()).cpu()
            first_succ[(first_succ < 0) & aligned] = t + 1
            live &= ~dones.bool()
            if not bool(live.any()):
                break
    print(f"[demo] stored {buf.filled} states; episode lengths {ep_len.tolist()}; first success step {first_succ.tolist()}", flush=True)
    ok = (first_succ >= 0).nonzero().flatten().tolist()
    assert ok, "no env succeeded; rerun with another --seed"
    src = max(ok, key=lambda e: int(first_succ[e]))  # the successful episode that takes longest (most of the task)
    print(f"[demo] source env {src}: success at step {int(first_succ[src])}, episode length {int(ep_len[src])}", flush=True)

    # 3 distinct states sampled uniformly from the source env's states before its first success (succeeded states
    # are not reset targets)
    f = slice(0, buf.filled)
    pool = ((buf.src_env[f] == src) & (buf.src_step[f] < int(first_succ[src]))).nonzero().flatten()
    gen = torch.Generator(device=dev).manual_seed(args_cli.sample_seed)
    idx = pool[torch.randperm(pool.numel(), generator=gen, device=dev)[:3]]
    idx = idx[buf.src_step[idx].argsort()]
    states = buf.at(idx)
    src_steps = buf.src_step[idx].tolist()
    targets = torch.tensor([e for e in range(N) if e != src][:3], device=dev)
    term._reset_to(states, env_ids=targets, is_relative=True)
    for _ in range(3):
        refresh()
    back = scene_state()

    os.makedirs(args_cli.out, exist_ok=True)
    rows, report = [], []
    for k, (env_id, step) in enumerate(zip(targets.tolist(), src_steps)):
        errs = {"/".join(p[1:]): (get_path(back, p)[env_id] - get_path(states, p)[k]).abs().max().item() for p in paths}
        worst = max(errs, key=errs.get)
        report.append(f"sample {k}: trajectory step {step} -> env {env_id}; max |read-back - sampled| per leaf: "
                      + ", ".join(f"{n} {v:.2e}" for n, v in errs.items()))
        left = label(frames[step][src], f"env {src} expert trajectory, step {step}")
        right = label(frame(env_id), f"env {env_id} right after reset to that state (worst leaf err {errs[worst]:.1e})")
        rows.append(np.concatenate([left, np.full((OV_H, 8, 3), 255, np.uint8), right], 1))
    sheet = np.concatenate([np.concatenate([r, np.full((8, r.shape[1], 3), 255, np.uint8)], 0) for r in rows], 0)
    Image.fromarray(sheet).save(os.path.join(args_cli.out, "visited_reset_comparison.png"))
    iio.mimwrite(os.path.join(args_cli.out, f"expert_trajectory_env{src}.mp4"),
                 [label(f[src], f"env {src} expert trajectory, step {t}" + ("  SUCCESS" if 0 <= first_succ[src] <= t else ""))
                  for t, f in enumerate(frames[: int(ep_len[src])])], fps=20, macro_block_size=1)
    with open(os.path.join(args_cli.out, "report.txt"), "w") as fh:
        fh.write("\n".join(report) + "\n")
    print("\n".join(report), flush=True)
    print(f"[demo] wrote {args_cli.out}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
