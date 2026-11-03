"""Stage 2 integration test (real env, no stubs): after every env step, an independent re-implementation of the
capture rules decides which envs' states should have entered the reset event's VisitedStateBuffer, and the rows
written that step must be exactly those envs' live scene states (in env order, with env id and episode step).
Perturbations exercise the rare rules (peg out of the box, fast peg, a NaN state); a capture_fraction=0.5 phase
checks subsampling; two rule mutants (no success filter, expert envs allowed) must be caught.

usage: run_in_sif.sh scripts/reinforcement_learning/flashsac/test_visited_capture_env.py --task <...-ExpertEnvs-Visited-v0>
    --num_envs 64 --enable_cameras --checkpoint <ppo ckpt> <hydra overrides>
"""
import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=200)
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
from uwlab_tasks.manager_based.manipulation.omnireset.mdp import events as ev  # noqa: E402
from uwlab_tasks.manager_based.manipulation.omnireset.mdp.visited_states import get_path, leaf_paths  # noqa: E402
from uwlab_tasks.utils.hydra import hydra_task_config  # noqa: E402

failures = []


def require(cond, msg):
    if not cond:
        failures.append(msg)
        if len(failures) <= 12:
            print(f"FAIL {msg}", flush=True)


def _t(x):
    return x.torch if hasattr(x, "torch") else x


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env = make_flashsac_env(gym.make(args_cli.task, cfg=env_cfg), FlashSACVecEnvWrapper, agent_cfg.clip_actions,
                            agent_cfg.action_bound, agent_cfg.action_bound_scale)
    base, dev, N = env.unwrapped, env.unwrapped.device, env.unwrapped.num_envs
    expert = load_expert_policy(env, args_cli.task, "rsl_rl_cfg_entry_point", args_cli.checkpoint, dev)
    term = base.event_manager.get_term_cfg("reset_from_reset_states").func
    params = env_cfg.events.reset_from_reset_states.params
    every, vc = int(params["expert_env_every"]), term.visited_cfg
    cmd, robot, peg = base.command_manager.get_term("task_command"), base.scene["robot"], base.scene["insertive_object"]

    # independent re-implementation of the rules (from the cfg and the raw datasets, not the term's tensors)
    paths = leaf_paths(term.datasets[0]["initial_state"])
    pegs = torch.cat([d["initial_state"]["rigid_object"]["insertive_object"]["root_pose"][:, :3] for d in term.datasets])
    m = torch.tensor([vc["peg_box_margin_xy"], vc["peg_box_margin_xy"], 0.0], device=dev)
    lo = pegs.min(0).values - m - torch.tensor([0, 0, vc["peg_z_below"]], device=dev)
    hi = pegs.max(0).values + m + torch.tensor([0, 0, vc["peg_z_above"]], device=dev)
    expert_envs = torch.arange(N, device=dev) % every == 0
    print(f"[test] N={N} expert envs={int(expert_envs.sum())} leaves={len(paths)} peg box lo={lo.tolist()} hi={hi.tolist()}", flush=True)

    def live_state():
        full = base.scene.get_state(is_relative=True)
        return {p: _t(get_path(full, p)).clone() for p in paths}

    def expected_keep(st):
        q, qd, lim = _t(robot.data.joint_pos), _t(robot.data.joint_vel), _t(robot.data.joint_vel_limits)
        finite = torch.stack([torch.isfinite(v).flatten(1).all(1) for v in st.values()]).all(0)
        pos = st[("rigid_object", "insertive_object", "root_pose")][:, :3]
        vel = st[("rigid_object", "insertive_object", "root_velocity")][:, :3]
        return (~expert_envs & (base.episode_length_buf > 0) & finite & ~(q.abs() > 100).any(1) & ~(qd.abs() > 2 * lim).any(1)
                & ((pos >= lo) & (pos <= hi)).all(1) & (vel.norm(dim=1) <= vc["peg_speed_max"])
                & ~(cmd.orientation_aligned & cmd.position_aligned))

    rule_hits = {r: 0 for r in term.visited_rules}
    obs = env.get_observations()
    seen_injected = {"peg_out_of_box": False, "peg_fast": False}

    def step_and_check(t, phase="exact"):
        nonlocal obs  # noqa: F824
        n0 = term.visited.filled if term.visited is not None else 0
        act = to_policy_space(expert(obs.select("policy")), env.action_scale, env.action_bias)
        obs, _, dones, _ = env.step(act)
        st = live_state()
        want = expected_keep(st)
        buf = term.visited
        n1 = buf.filled
        got_slots = torch.arange(n0, n1, device=dev)
        got_envs = buf.src_env[got_slots]
        if phase == "exact":
            want_envs = want.nonzero().flatten()
            require(torch.equal(got_envs, want_envs), f"step {t}: captured envs {got_envs.tolist()[:8]}.. != expected {want_envs.tolist()[:8]}..")
            if torch.equal(got_envs, want_envs):
                for p in paths:
                    require(torch.equal(buf.storage[buf.paths.index(p)][got_slots], st[p][want_envs]), f"step {t}: stored {p} != live state")
                require(torch.equal(buf.src_step[got_slots], base.episode_length_buf[want_envs].long()), f"step {t}: wrong episode steps")
        else:  # subsampled: a subset of the valid envs
            require(bool(want[got_envs].all()) if got_envs.numel() else True, f"step {t}: kept an invalid env under subsampling")
        fails = term.visited_rule_masks(term._visited_scene_state())
        for r in rule_hits:
            rule_hits[r] += int(fails[r].sum())
        return want, got_envs

    with torch.no_grad():
        for t in range(args_cli.steps):
            if t == 30:  # env 5: peg 1 m outside the box
                pose = _t(peg.data.root_pose_w)[5:6].clone()
                pose[:, 0] += 1.0
                peg.write_root_pose_to_sim(pose, env_ids=torch.tensor([5], device=dev))
                peg.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev), env_ids=torch.tensor([5], device=dev))
            if t == 40:  # env 6: fast peg
                v = torch.zeros(1, 6, device=dev)
                v[:, 2] = 5.0
                peg.write_root_velocity_to_sim(v, env_ids=torch.tensor([6], device=dev))
            want, _ = step_and_check(t)
            if t == 30:
                seen_injected["peg_out_of_box"] = not bool(want[5])
            if t == 40:
                seen_injected["peg_fast"] = not bool(want[6])
                speed = _t(peg.data.root_lin_vel_w)[6].norm().item()
                print(f"[test] in-sim fast-peg injection: env 6 peg speed at capture {speed:.2f} m/s, rejected={seen_injected['peg_fast']}", flush=True)
        require(seen_injected["peg_out_of_box"], "in-sim out-of-box injection not rejected")
        # synthetic states through the rule function: exactly the perturbed envs are flagged (vs the unperturbed state)
        base_masks = term.visited_rule_masks(term._visited_scene_state())
        for rule, env_id, edit in (("non_finite", 7, lambda st: st["rigid_object"]["insertive_object"]["root_pose"].__setitem__((7, 0), float("nan"))),
                                   ("peg_fast", 6, lambda st: st["rigid_object"]["insertive_object"]["root_velocity"].__setitem__((6, 2), 5.0)),
                                   ("peg_out_of_box", 8, lambda st: st["rigid_object"]["insertive_object"]["root_pose"].__setitem__((8, 0), float(hi[0]) + 1.0))):
            st = term._visited_scene_state()
            edit(st)
            flagged = term.visited_rule_masks(st)[rule] & ~base_masks[rule]
            require(flagged.nonzero().flatten().tolist() == [env_id], f"synthetic {rule}: newly flagged {flagged.nonzero().flatten().tolist()} (want [{env_id}])")
            print(f"[test] synthetic {rule} on env {env_id}: newly flagged {flagged.nonzero().flatten().tolist()}", flush=True)
        # subsampling phase
        vc["capture_fraction"] = 0.5
        kept = valid = 0
        for t in range(30):
            want, got = step_and_check(args_cli.steps + t, phase="subsample")
            kept += got.numel()
            valid += int(want.sum())
        frac = kept / max(valid, 1)
        sd = (0.25 / max(valid, 1)) ** 0.5
        require(abs(frac - 0.5) < 5 * sd, f"capture_fraction 0.5 kept {frac:.3f} of {valid} valid states")
        print(f"[test] subsampling: kept {kept}/{valid} = {frac:.3f} (5 sd = {5 * sd:.3f})", flush=True)
        vc["capture_fraction"] = 1.0
        n_ok = len(failures)
        print(f"[test] rule hits over the run: {rule_hits}; buffer filled {term.visited.filled}", flush=True)
        print(f"[test] last_log: { {k: round(v, 4) for k, v in term.last_log.items() if k.startswith('visited/')} }", flush=True)

        # mutants: the same per-step check must fail
        orig = ev.MultiResetManager.visited_rule_masks
        for name, drop in (("no success filter", "succeeded"), ("expert envs allowed", "expert_env")):
            def mutant(self, state, _drop=drop):
                masks = orig(self, state)
                masks[_drop] = torch.zeros_like(masks[_drop])
                return masks
            ev.MultiResetManager.visited_rule_masks = mutant
            # fresh expert-env episodes: their states stay valid (and unsucceeded) except for the expert rule
            base._reset_idx(expert_envs.nonzero().flatten())
            obs = env.get_observations()
            before = len(failures)
            for t in range(10):
                step_and_check(10_000 + t)
            caught = len(failures) > before
            del failures[before:]
            ev.MultiResetManager.visited_rule_masks = orig
            print(f"{'mutant caught  ' if caught else 'MUTANT SURVIVED'} {name}", flush=True)
            if not caught:
                failures.append(f"mutant survived: {name}")
    print("ALL PASS" if not failures else f"{len(failures)} FAILURES", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
