"""Visual check that a visited-state reset continues the trajectory: the state PPO expert runs one episode from
ObjectAnywhereEEAnywhere in every env while each step's scene state goes into a VisitedStateBuffer; 6 pre-success
states of the successful episode that takes longest are written, one at a time, back into that same env (same
visuals, same startup-randomized friction/mass) through the real reset path (base._reset_idx -> MultiResetManager
visited branch inside env.step, so reset events re-randomize gains and obs are recomputed as in training), and
the expert runs a full episode from each. Writes one sequential video (per sample: source from that step | reset
env continuation) and a report of peg deviation and success timing.

usage: run_in_sif.sh scripts/reinforcement_learning/flashsac/demo_visited_continue.py --task <...-ExpertEnvs-Visited-v0>
    --num_envs 8 --enable_cameras --checkpoint <ppo ckpt> --out <dir> <hydra overrides>
"""
import argparse
import os
import sys
from types import SimpleNamespace

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--n_samples", type=int, default=6)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--seed", type=int, default=3)
parser.add_argument("--sample_seed", type=int, default=0)
parser.add_argument("--agent", type=str, default="flashsac_cfg_entry_point")
parser.add_argument("--eye", type=float, nargs=3, default=(1.05, 0.30, 0.42))
parser.add_argument("--lookat", type=float, nargs=3, default=(0.40, 0.0, 0.06))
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


def label(img: np.ndarray, text: str, color=(255, 255, 0)) -> np.ndarray:
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 28], fill=(0, 0, 0))
    d.text((8, 4), text, fill=color, font=FONT)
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
    dev, N, horizon = base.device, base.num_envs, int(base.max_episode_length)
    expert = load_expert_policy(env, args_cli.task, "rsl_rl_cfg_entry_point", args_cli.checkpoint, dev)
    term = base.event_manager.get_term_cfg("reset_from_reset_states").func
    cmd, peg = base.command_manager.get_term("task_command"), base.scene["insertive_object"]
    overview = base.scene.sensors["overview_camera"]
    origins = base.scene.env_origins
    eye, target = torch.tensor(args_cli.eye, device=dev), torch.tensor(args_cli.lookat, device=dev)
    overview.set_world_poses_from_view(origins + eye, origins + target)
    cams = [overview] + [base.scene.sensors[k] for k in ("side_camera", "wrist_camera") if k in base.scene.sensors]

    def refresh():
        base.sim.forward()
        base.scene.update(0.0)
        base.sim.render()
        for c in cams:
            c.update(base.physics_dt, force_recompute=True)

    def rgb():
        return _t(overview.data.output["rgb"])[..., :3].to(torch.uint8).cpu().numpy()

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

    def peg_pos():
        return (_t(peg.data.root_pos_w) - origins).cpu()

    def aligned():
        return (cmd.orientation_aligned & cmd.position_aligned).cpu()

    buf = VisitedStateBuffer(N * horizon, scene_state(), dev)
    obs = env.get_observations()
    for _ in range(5):
        refresh()
    env_ids = torch.arange(N, device=dev)
    live = torch.ones(N, dtype=torch.bool, device=dev)
    ep_len = torch.zeros(N, dtype=torch.long)
    first_succ = torch.full((N,), -1, dtype=torch.long)
    frames, pegs = [], []  # step t: overview of every env / peg position of every env

    om = base.observation_manager
    group = "policy"
    term_names, term_dims = om.active_terms[group], [int(torch.tensor(d).prod()) for d in om.group_obs_term_dim[group]]
    exp_obs, exp_act = [], []  # source env: expert input obs and raw expert action per step

    def act(log=None):
        o = obs.select(group)
        raw = expert(o)
        if log is not None:
            log.append((_t(o[group] if hasattr(o, "keys") and group in o.keys() else o).clone().cpu(), raw.clone().cpu()))
        return to_policy_space(raw, env.action_scale, env.action_bias)

    def per_term(a, b):
        out, i = {}, 0
        for n, d in zip(term_names, term_dims):
            out[n] = (a[i:i + d] - b[i:i + d]).abs().max().item()
            i += d
        return out

    with torch.no_grad():
        # ---------------- source rollout ----------------
        for t in range(horizon):
            frames.append(rgb())
            pegs.append(peg_pos())
            buf.push(scene_state(), live, env_ids=env_ids, steps=torch.full((N,), t, device=dev))
            ep_len[live.cpu()] = t + 1
            log = []
            obs, _, dones, _ = env.step(act(log))
            exp_obs.append(log[0][0])
            exp_act.append(log[0][1])
            ok = (aligned() & live.cpu() & ~dones.bool().cpu())
            first_succ[(first_succ < 0) & ok] = t + 1
            live &= ~dones.bool()
            if not bool(live.any()):
                break
        print(f"[demo] episode lengths {ep_len.tolist()}; first success step {first_succ.tolist()}", flush=True)
        succ_envs = (first_succ >= 0).nonzero().flatten().tolist()
        assert succ_envs, "no env succeeded; rerun with another --seed"
        src = max(succ_envs, key=lambda e: int(first_succ[e]))
        print(f"[demo] source env {src}: success at step {int(first_succ[src])}, episode length {int(ep_len[src])}", flush=True)

        # ---------------- 6 pre-success states, written through the real reset path ----------------
        f = slice(0, buf.filled)
        pool = ((buf.src_env[f] == src) & (buf.src_step[f] < int(first_succ[src]))).nonzero().flatten()
        gen = torch.Generator(device=dev).manual_seed(args_cli.sample_seed)
        idx = pool[torch.randperm(pool.numel(), generator=gen, device=dev)[: args_cli.n_samples]]
        idx = idx[buf.src_step[idx].argsort()]
        src_steps = buf.src_step[idx].tolist()
        real_visited = term.visited
        M = len(idx)
        c_len = torch.zeros(M, dtype=torch.long)
        c_succ = torch.full((M,), -1, dtype=torch.long)
        c_frames, c_pegs, rbs = [], [], []
        for k in range(M):
            one = idx[k:k + 1]
            term.visited = SimpleNamespace(filled=buf.filled, src_step=buf.src_step, push=lambda *a, **kw: None,
                                           sample=lambda n, generator=None, _i=one: (buf.at(_i), _i))
            term._visited_reset_ids = lambda ids: ids[ids == src]
            # the reset happens inside env.step, as in training: time the episode out so this step resets the env
            # (and recomputes obs after the reset); the step's action only ends the old episode
            base.episode_length_buf[src] = int(base.max_episode_length)
            try:
                obs, _, dones, _ = env.step(act())
            finally:
                term.visited = real_visited
                del term._visited_reset_ids
            assert bool(dones[src]), "forced time-out did not reset the env"
            refresh()
            back, want = scene_state(), buf.at(one)
            rbs.append(max((get_path(back, p)[src] - get_path(want, p)[0]).abs().max().item() for p in paths))
            assert int(term.reset_source[src]) == 1
            fr, pg, clog = [], [], []
            for i in range(horizon):
                fr.append(rgb()[src])
                pg.append(peg_pos()[src])
                c_len[k] = i + 1
                obs, _, dones, _ = env.step(act(clog if i < 5 else None))
                if c_succ[k] < 0 and bool(aligned()[src]) and not bool(dones[src]):
                    c_succ[k] = i + 1
                if bool(dones[src]):
                    break
            s0 = src_steps[k]
            diffs = per_term(clog[0][0][src], exp_obs[s0][src])
            print(f"[diag] sample {k} (step {s0}): post-reset obs vs source obs, max |diff| per term "
                  + ", ".join(f"{n} {v:.3f}" for n, v in diffs.items()), flush=True)
            print(f"[diag] sample {k}: raw expert action [x y z rx ry rz grip] source steps {s0}..{s0 + 4} vs +0..+4:\n"
                  + "\n".join(f"    src {exp_act[s0 + j][src].numpy().round(2).tolist()}   reset {clog[j][1][src].numpy().round(2).tolist()}"
                               for j in range(min(5, len(clog), len(exp_act) - s0))), flush=True)
            c_frames.append(fr)
            c_pegs.append(pg)
            print(f"[demo] sample {k}: env {src} reset to its own step {src_steps[k]} (read-back {rbs[-1]:.1e}); "
                  f"continuation {int(c_len[k])} steps, success at +{int(c_succ[k])}", flush=True)
        rb = max(rbs)

    # ---------------- outputs ----------------
    os.makedirs(args_cli.out, exist_ok=True)
    sep = np.full((OV_H, 8, 3), 255, np.uint8)
    video, report = [], []
    S, Ls = int(first_succ[src]), int(ep_len[src])
    for k in range(M):
        s, e = src_steps[k], src
        n_src, n_cont = Ls - s, int(c_len[k])
        dev_mm = [(pegs[s + i][src] - c_pegs[k][i]).norm().item() * 1e3 for i in range(min(n_src, n_cont))]
        cs = int(c_succ[k])
        line = (f"sample {k}: env {e} reset to its own step {s}; source succeeds {S - s} steps later, continuation "
                f"{'succeeds ' + str(cs) + ' steps after reset' if cs >= 0 else 'does NOT succeed'} "
                f"(episode {n_cont} steps); peg |source - continuation| mm at +0/+5/+10/+20/+40 steps: "
                + "/".join(f"{dev_mm[j]:.1f}" if j < len(dev_mm) else "-" for j in (0, 5, 10, 20, 40)))
        report.append(line)
        print(line, flush=True)
        for i in range(max(n_src, n_cont)):
            ls = min(i, n_src - 1)
            lt = s + ls
            left = label(frames[lt][src], f"sample {k + 1}/{M}  SOURCE env {src}, step {lt}" + ("  SUCCESS" if lt >= S else "")
                         + ("  (ended)" if i >= n_src else ""))
            lc = min(i, n_cont - 1)
            right = label(c_frames[k][lc], f"same env RESET to step {s}: step {s}+{lc}"
                          + ("  SUCCESS" if 0 <= cs <= lc else "") + ("  (ended)" if i >= n_cont else ""),
                          color=(120, 255, 120))
            video.append(np.concatenate([left, sep, right], 1))
    iio.mimwrite(os.path.join(args_cli.out, "visited_reset_continuations.mp4"), video, fps=20, macro_block_size=1)
    iio.mimwrite(os.path.join(args_cli.out, f"source_trajectory_env{src}.mp4"),
                 [label(fr[src], f"SOURCE env {src}, step {t}" + ("  SUCCESS" if t >= S else "")) for t, fr in enumerate(frames[:Ls])],
                 fps=20, macro_block_size=1)
    with open(os.path.join(args_cli.out, "report.txt"), "w") as fh:
        fh.write(f"source env {src}: ObjectAnywhereEEAnywhere start, success at step {S}, episode length {Ls}\n"
                 f"reset read-back max err {rb:.2e}\n" + "\n".join(report) + "\n")
    print(f"[demo] wrote {args_cli.out}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
