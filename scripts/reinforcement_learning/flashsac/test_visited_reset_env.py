"""Stage 3 integration test (real env, no stubs): expert envs reset to visited states with probability p_visited.

A. fidelity (raw self-rewind, same env so same randomized dynamics): snapshot every env's captured-state tree at t0,
   roll H recorded actions, rewind to the snapshot with the reset term's own _reset_to and replay them; compare with a
   second rewind (replay floor) and with a 1 mm peg-perturbed rewind (sensitivity scale).
B. real reset path: every reset call is hooked; the test keeps its own record of each env's episode source and checks
   (1) visited resets only hit expert envs and only once the buffer holds min_fill states, (2) the per-call rate is
   binomial(p_visited), (3) the post-reset scene state equals the ring entry at the drawn slot, (4) visited starts do
   not launch the peg and grasped starts keep the grasp, (5) the per-source success values the term pushes equal the
   test's own (alignment at reset time, attributed to the finishing episode's source).
C. mutants (all must be caught): policy envs eligible, off-by-one slot, min_fill ignored, success attributed after the
   reset.

usage: run_in_sif.sh scripts/reinforcement_learning/flashsac/test_visited_reset_env.py --task <...-ExpertEnvs-Visited-v0>
    --num_envs 64 --enable_cameras --checkpoint <ppo ckpt> <hydra overrides>
"""
import argparse
import copy
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--agent", type=str, default="flashsac_cfg_entry_point")
parser.add_argument("--expert_env_every", type=int, default=2)
parser.add_argument("--p_visited", type=float, default=0.5)
parser.add_argument("--min_fill", type=int, default=2000)
parser.add_argument("--t0", type=int, default=40)
parser.add_argument("--horizon", type=int, default=30)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--forced_rounds", type=int, default=20)
parser.add_argument("--only_a", action="store_true")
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
from uwlab_rl.flashsac import make_flashsac_env  # noqa: E402
from uwlab_rl.flashsac.expert_envs import load_expert_policy, to_policy_space  # noqa: E402
from uwlab_tasks.manager_based.manipulation.omnireset.mdp import events as ev  # noqa: E402
from uwlab_tasks.manager_based.manipulation.omnireset.mdp.visited_states import get_path  # noqa: E402
from uwlab_tasks.utils.hydra import hydra_task_config  # noqa: E402

failures = []


def require(cond, msg):
    if not cond:
        failures.append(msg)
        if len(failures) <= 12:
            print(f"FAIL {msg}", flush=True)


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def pct(x, q):
    return float(torch.quantile(x.float(), q)) if x.numel() else float("nan")


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    params = env_cfg.events.reset_from_reset_states.params
    params["expert_env_every"] = args_cli.expert_env_every
    params["visited"] = dict(params["visited"], p_visited=args_cli.p_visited, min_fill=args_cli.min_fill)
    env = make_flashsac_env(gym.make(args_cli.task, cfg=env_cfg), FlashSACVecEnvWrapper, agent_cfg.clip_actions,
                            agent_cfg.action_bound, agent_cfg.action_bound_scale)
    base, dev, N = env.unwrapped, env.unwrapped.device, env.unwrapped.num_envs
    expert = load_expert_policy(env, args_cli.task, "rsl_rl_cfg_entry_point", args_cli.checkpoint, dev)
    term = base.event_manager.get_term_cfg("reset_from_reset_states").func
    vc = term.visited_cfg
    cmd, robot, peg = base.command_manager.get_term("task_command"), base.scene["robot"], base.scene["insertive_object"]
    expert_envs = torch.arange(N, device=dev) % args_cli.expert_env_every == 0
    require(torch.equal(term.expert_mask, expert_envs), "expert mask != every-k envs")
    fingers = [i for i, n in enumerate(robot.body_names) if "inner_finger" in n and "knuckle" not in n]
    print(f"[test] N={N} expert envs={int(expert_envs.sum())} p_visited={vc['p_visited']} min_fill={vc['min_fill']} "
          f"finger bodies={[robot.body_names[i] for i in fingers]}", flush=True)
    paths = term.visited_paths

    def scene_state():
        full = base.scene.get_state(is_relative=True)
        return {p: _t(get_path(full, p)).clone() for p in paths}

    def peg_finger_dist():
        mid = _t(robot.data.body_pos_w)[:, fingers].mean(1)
        return (_t(peg.data.root_pos_w) - mid).norm(dim=1)

    peg_z_min = min(d["initial_state"]["rigid_object"]["insertive_object"]["root_pose"][:, 2].min().item() for d in term.datasets)

    fj = robot.joint_names.index("finger_joint")

    def lifted():
        return _t(peg.data.root_pos_w)[:, 2] - base.scene.env_origins[:, 2] > peg_z_min + 0.02

    def grasped():  # peg lifted >= 2 cm above the lowest dataset peg height with the gripper closed
        return lifted() & (_t(robot.data.joint_pos)[:, fj] > 0.2)

    obs = env.get_observations()

    def expert_act():
        return to_policy_space(expert(obs.select("policy")), env.action_scale, env.action_bias)

    with torch.no_grad():
        # ---------------- A. fidelity by self-rewind ----------------
        for _ in range(args_cli.t0):
            obs, _, _, _ = env.step(expert_act())
        snap = term._visited_scene_state()
        len0 = base.episode_length_buf.clone()
        dist0, g0 = peg_finger_dist(), grasped()
        delay_bufs = ("positions_delay_buffer", "velocities_delay_buffer", "efforts_delay_buffer")
        hist0 = {(n, b): copy.deepcopy(getattr(a, b)) for n, a in robot.actuators.items() for b in delay_bufs if hasattr(a, b)}
        from isaaclab_newton.physics.newton_manager import NewtonManager

        def solver_arrays():  # every warp array of the MuJoCo-Warp data and the Newton states/control (one level deep)
            out = {}
            roots = {"mjw_data": NewtonManager._solver.mjw_data, "state_0": NewtonManager._state_0,
                     "state_1": NewtonManager._state_1, "control": NewtonManager._control}
            for rn, root in roots.items():
                for k, v in vars(root).items():
                    if isinstance(v, wp.array):
                        out[(rn, k)] = v
                    elif hasattr(v, "__dict__") and not isinstance(v, type):
                        for kk, vv in vars(v).items():
                            if isinstance(vv, wp.array):
                                out[(rn, k, kk)] = vv
            return out
        solver0 = {k: wp.clone(v) for k, v in solver_arrays().items()}
        targets0 = {k: _t(getattr(robot.data, k)).clone() for k in ("joint_pos_target", "joint_vel_target", "joint_effort_target")}
        q_all = _t(robot.data.joint_pos)
        print(f"[A] t0 joint position target - joint position, max |.| per joint: "
              f"{dict(zip(robot.joint_names, (targets0['joint_pos_target'] - q_all).abs().amax(0).tolist()))}", flush=True)
        print(f"[A] solver snapshot: {len(solver0)} warp arrays", flush=True)
        q0 = _t(robot.data.joint_pos)[:, fj]
        print(f"[A] t0: peg-finger dist m quantiles 10/50/90 {pct(dist0, .1):.3f}/{pct(dist0, .5):.3f}/{pct(dist0, .9):.3f}; "
              f"finger_joint 10/50/90 {pct(q0, .1):.3f}/{pct(q0, .5):.3f}/{pct(q0, .9):.3f}; delay buffers {sorted(hist0)}", flush=True)

        def roll(actions=None):
            nonlocal obs
            traj, acts, done_any = [], [], torch.zeros(N, dtype=torch.bool, device=dev)
            for h in range(args_cli.horizon):
                a = expert_act() if actions is None else actions[h]
                acts.append(a)
                obs, _, d, _ = env.step(a)
                done_any |= d.bool()
                st = scene_state()
                traj.append(torch.cat([st[("rigid_object", "insertive_object", "root_pose")][:, :3],
                                       st[("articulation", "robot", "joint_position")]], 1))
            return torch.stack(traj, 1), acts, done_any

        def rewind(tree, history=False, solver=False):
            term._reset_to(tree, env_ids=torch.arange(N, device=dev), is_relative=True)
            robot.set_joint_velocity_target(torch.zeros_like(_t(robot.data.joint_vel)))  # as the reset term does
            if history:  # also the actuator command history, which no reset restores
                for (n, b), v in hist0.items():
                    setattr(robot.actuators[n], b, copy.deepcopy(v))
            base.episode_length_buf[:] = len0
            base.scene.write_data_to_sim()
            if solver:
                robot.set_joint_position_target(targets0["joint_pos_target"])
                robot.set_joint_velocity_target(targets0["joint_vel_target"])
                robot.set_joint_effort_target(targets0["joint_effort_target"])
                base.scene.write_data_to_sim()
                for k, v in solver_arrays().items():
                    if k in solver0 and v.shape == solver0[k].shape:
                        wp.copy(v, solver0[k])
            base.sim.forward()
            base.scene.update(0.0)

        orig, acts, d0 = roll()
        rewind(snap)
        back = scene_state()
        rb_err = max((get_path(snap, p) - back[p]).abs().max().item() for p in paths)
        print(f"[A] rewind read-back max err {rb_err:.2e}", flush=True)
        require(rb_err < 1e-4, "rewind read-back mismatch")
        rw1, _, d1 = roll(acts)
        rewind(snap)
        rw2, _, d2 = roll(acts)
        pert = {k: {kk: {kkk: vvv.clone() for kkk, vvv in vv.items()} for kk, vv in v.items()} for k, v in snap.items()}
        pert["rigid_object"]["insertive_object"]["root_pose"][:, 0] += 0.001
        rewind(pert)
        rp, _, d3 = roll(acts)
        rewind(snap, history=True)
        rh, _, d4 = roll(acts)
        rewind(snap, history=True, solver=True)
        rs, _, d5 = roll(acts)
        ok = ~(d0 | d1 | d2 | d3 | d4 | d5)
        grasped0 = ok & g0

        def err(a, b):  # per env: max over the horizon of peg position error (mm) and joint error (mrad)
            return (a - b)[..., :3].norm(dim=-1).amax(1)[ok] * 1e3, (a - b)[..., 3:].abs().amax((1, 2))[ok] * 1e3
        e_ro, j_ro = err(rw1, orig)
        e_rr, j_rr = err(rw2, rw1)
        e_rp, j_rp = err(rp, rw1)
        e_ho, j_ho = err(rh, orig)
        e_so, j_so = err(rs, orig)
        print(f"[A] {int(ok.sum())}/{N} envs alive through all 6 rollouts ({int(grasped0.sum())} grasped at t0), H={args_cli.horizon}", flush=True)
        for name, e, j in (("rewind vs original", e_ro, j_ro), ("rewind+actuator history vs original", e_ho, j_ho),
                           ("rewind+history+targets+solver vs original", e_so, j_so),
                           ("rewind vs rewind (floor)", e_rr, j_rr),
                           ("1mm peg perturbation vs rewind", e_rp, j_rp)):
            print(f"[A] {name:44s} peg max-err mm median {pct(e, .5):.4f} p90 {pct(e, .9):.4f} max {e.max().item():.4f} | "
                  f"joint max-err mrad median {pct(j, .5):.4f} p90 {pct(j, .9):.4f}", flush=True)
        # the harness is exact iff a full sim restore reproduces the original to the replay floor; the 12-leaf state
        # (what a visited reset writes) must stay below the dynamics' own 1 mm sensitivity
        require(pct(j_so, .5) <= 2 * pct(j_rr, .5) + 1e-3, "full sim restore does not reach the replay floor")
        if args_cli.only_a:
            print("ALL PASS" if not failures else f"{len(failures)} FAILURES", flush=True)
            env.close()
            return

        # ---------------- B. real reset path ----------------
        src = torch.zeros(N, dtype=torch.long, device=dev)  # the test's own record of each episode's source
        calls, pushes = [], []
        orig_call = ev.MultiResetManager.__call__
        orig_log = ev.MultiResetManager._log_success_by_source

        def hooked_call(self, env_, env_ids, *a, **k):
            ids = torch.arange(N, device=dev) if env_ids is None else env_ids
            rec = dict(ids=ids.clone(), filled=self.visited.filled if self.visited is not None else 0,
                       finished=(base.episode_length_buf[ids] > 0) & expert_envs[ids],
                       succ=(cmd.orientation_aligned & cmd.position_aligned)[ids].clone(), src_before=src[ids].clone())
            self.last_visited_reset = None
            orig_call(self, env_, env_ids, *a, **k)
            vis = self.last_visited_reset
            rec["vis"], rec["slots"] = (vis[0], vis[1]) if vis is not None else (ids[:0], ids[:0])
            src[ids] = 0
            src[rec["vis"]] = 1
            calls.append(rec)

        def recorded_log(self, env_ids):
            for name in ("dataset", "visited"):
                rm = self.expert_success_by_source[name]
                if not hasattr(rm, "_orig_push"):
                    rm._orig_push = rm.push
                    rm.push = (lambda v, _n=name, _rm=rm: (pushes.append((_n, v.clone())), _rm._orig_push(v)))
            orig_log(self, env_ids)

        ev.MultiResetManager.__call__ = hooked_call
        ev.MultiResetManager._log_success_by_source = recorded_log
        tracked = []  # (env, steps since visited reset, grasped at reset, dist at reset)
        follow = {}
        launch = {"visited": [], "dataset": []}

        def check_calls(new_calls):
            for rec in new_calls:
                vis, slots, ids = rec["vis"], rec["slots"], rec["ids"]
                if vis.numel():
                    require(bool(expert_envs[vis].all()), f"visited reset on policy envs {vis[~expert_envs[vis]].tolist()}")
                    require(rec["filled"] >= vc["min_fill"], f"visited reset with only {rec['filled']} states (< min_fill)")
                    require(bool(torch.isin(vis, ids).all()), "visited env not in the reset batch")
                    require(not bool(expert_envs[term.visited.src_env[slots]].any()), "drew a state captured on an expert env")
                # independent success attribution: (source, success) of each finishing expert episode in this call
                want = [(("dataset", "visited")[int(s)], float(v)) for s, v, f in
                        zip(rec["src_before"].tolist(), rec["succ"].tolist(), rec["finished"].tolist()) if f]
                rec["want_push"] = sorted(want)

        def readback(rec, st):
            for e, s in zip(rec["vis"].tolist(), rec["slots"].tolist()):
                stored = term.visited.at(torch.tensor([s], device=dev))
                worst = max((get_path(stored, p)[0] - st[p][e]).abs().max().item() for p in paths)
                require(worst < 1e-4, f"env {e}: post-reset state != ring slot {s} (max err {worst:.2e})")
                rec.setdefault("readback", []).append(worst)

        # per-step history for the paired control: ring slot -> (global step, source env), and each env's grasp state
        hist = dict(lf=[], dist=[], gr=[], reset=[])
        slot_step = torch.full((vc["capacity"],), -1, dtype=torch.long, device=dev)

        def held_from_source(slot):
            t, e = int(slot_step[slot]), int(term.visited.src_env[slot])
            if t < 0 or t + 10 >= len(hist["lf"]) or any(bool(hist["reset"][k][e]) for k in range(t + 1, t + 11)):
                return None
            return bool(hist["gr"][t][e]), bool(hist["lf"][t + 10][e]) and abs(float(hist["dist"][t + 10][e] - hist["dist"][t][e])) < 0.01

        def start_follow(rec, dist, gr):
            for e, sl in zip(rec["vis"].tolist(), rec["slots"].tolist()):
                follow[e] = dict(k=0, grasped=bool(gr[e]), d0=dist[e].item(), speed=0.0, kind="visited", slot=sl)
            for e in rec["ids"][expert_envs[rec["ids"]] & ~torch.isin(rec["ids"], rec["vis"])].tolist():
                follow[e] = dict(k=0, grasped=bool(gr[e]), d0=dist[e].item(), speed=0.0, kind="dataset", slot=-1)

        def step_real(n_steps, track=True):
            nonlocal obs
            for _ in range(n_steps):
                n_calls, n_push = len(calls), len(pushes)
                n0 = term.visited.filled if term.visited is not None else 0
                obs, _, _, _ = env.step(expert_act())
                slot_step[n0:term.visited.filled] = len(hist["lf"])
                new = calls[n_calls:]
                check_calls(new)
                got = sorted((n, float(x)) for n, v in pushes[n_push:] for x in v.tolist())
                require(got == sorted(w for r in new for w in r["want_push"]), f"success pushes {got[:6]} != expected")
                if not track:
                    continue
                st = scene_state()
                dist, gr, lf = peg_finger_dist(), grasped(), lifted()
                was_reset = torch.zeros(N, dtype=torch.bool, device=dev)
                for rec in new:
                    was_reset[rec["ids"]] = True
                for k, v in (("lf", lf), ("dist", dist), ("gr", gr), ("reset", was_reset)):
                    hist[k].append(v.clone())
                speed = _t(peg.data.root_lin_vel_w).norm(dim=1)
                for e in list(follow):
                    follow[e]["k"] += 1
                    follow[e]["speed"] = max(follow[e]["speed"], speed[e].item())
                    if follow[e]["k"] == 10:
                        f = follow.pop(e)
                        held = bool(lf[e]) and abs(dist[e].item() - f["d0"]) < 0.01  # still lifted, rigid with the fingers
                        tracked.append((e, f["grasped"], f["d0"], held, f["speed"], f["kind"], f["slot"]))
                for rec in new:
                    readback(rec, st)
                    start_follow(rec, dist, gr)

        step_real(args_cli.steps)
        n_vis_natural = sum(r["vis"].numel() for r in calls)
        for name in ("dataset", "visited"):  # full natural episodes only (the forced rounds below are 12 steps long)
            v = [x for r in calls for n, x in r["want_push"] if n == name]
            print(f"[B] natural expert episodes from {name} starts: {len(v)}, success {sum(v) / max(len(v), 1):.3f}", flush=True)
        print(f"[B] natural rollout: {len(calls)} reset calls, {n_vis_natural} visited resets, buffer filled {term.visited.filled}", flush=True)
        # forced resets of every env (buffer full): rate statistics and read-back on many draws
        n_before = len(calls)
        for _ in range(args_cli.forced_rounds):  # time every env out: the reset runs inside env.step, as in training
            base.episode_length_buf[:] = int(base.max_episode_length)
            step_real(13)
        forced = [c for c in calls[n_before:] if c["ids"].numel() == N]
        n_cand = sum(int(expert_envs[c["ids"]].sum()) for c in forced)
        n_vis = sum(c["vis"].numel() for c in forced)
        rate, sd = n_vis / max(n_cand, 1), (vc["p_visited"] * (1 - vc["p_visited"]) / max(n_cand, 1)) ** 0.5
        print(f"[B] forced rounds: {n_vis}/{n_cand} expert resets visited = {rate:.3f} (p={vc['p_visited']}, 4 sd = {4 * sd:.3f})", flush=True)
        require(abs(rate - vc["p_visited"]) < 4 * sd, "visited reset rate off p_visited")
        rb = [x for c in calls for x in c.get("readback", [])]
        print(f"[B] post-reset read-back vs ring slot: {len(rb)} visited resets checked, max err {max(rb) if rb else float('nan'):.2e}", flush=True)
        launch_rate = {k: sum(t[4] > 1 for t in tracked if t[5] == k) / max(sum(t[5] == k for t in tracked), 1)
                       for k in ("visited", "dataset")}
        print(f"[B] peg >1 m/s within 10 steps of reset: visited {launch_rate['visited']:.4f} vs dataset {launch_rate['dataset']:.4f}", flush=True)
        require(launch_rate["visited"] <= launch_rate["dataset"] + 0.01, "visited resets launch the peg more often than dataset resets")
        for kind in ("visited", "dataset"):
            rows = [t for t in tracked if t[5] == kind]
            g = [t for t in rows if t[1]]
            kept = sum(t[3] for t in g)
            speeds = torch.tensor([t[4] for t in rows]) if rows else torch.zeros(0)
            print(f"[B] {kind:7s} starts: {len(rows)} followed 10 steps; peg max speed median {pct(speeds, .5):.3f} "
                  f"p99 {pct(speeds, .99):.3f} m/s, >1 m/s {int((speeds > 1).sum())}; grasped at reset {len(g)}, still "
                  f"held after 10 steps (lifted, peg-finger distance within 1 cm) {kept}", flush=True)
            if kind == "visited":
                require(len(rows) > 0, "no visited start followed")
                # paired control: the source env's own outcome 10 steps after the captured state
                pairs = [(t[1], t[3], held_from_source(t[6])) for t in rows]
                pairs = [(gv, hv, src) for gv, hv, src in pairs if src is not None and src[0] and gv]
                n_p = len(pairs)
                hv_rate = sum(hv for _, hv, _ in pairs) / max(n_p, 1)
                hs_rate = sum(src[1] for _, _, src in pairs) / max(n_p, 1)
                both = sum(hv and src[1] for _, hv, src in pairs)
                print(f"[B] paired grasp control: {n_p} grasped visited starts with a known source continuation; held after "
                      f"10 steps: visited reset {hv_rate:.3f} vs source trajectory {hs_rate:.3f} (both held {both})", flush=True)
                require(n_p >= 20, f"only {n_p} paired grasped starts")
                require(hv_rate >= hs_rate - 0.15, "visited resets lose grasps the source trajectory kept")
        logs = {k: round(v, 4) for k, v in term.last_log.items() if k.startswith(("visited/reset", "visited/src", "Metrics/expert_env_from"))}
        print(f"[B] term log: {logs}", flush=True)
        n_pushed = {n: sum(v.numel() for m, v in pushes if m == n) for n in ("dataset", "visited")}
        print(f"[B] success pushes: {n_pushed}", flush=True)
        require(n_pushed["visited"] > 0, "no finished visited-start episode was attributed")
        require(bool(((term.reset_source == 1) == (src == 1)).all()), "term reset_source != test's record")
        n_ok = len(failures)

        # ---------------- C. mutants ----------------
        orig_ids, orig_sample = ev.MultiResetManager._visited_reset_ids, None

        def run_mutant(name, setup, teardown, steps=60):
            setup()
            before = len(failures)
            try:
                for _ in range(3):
                    base.episode_length_buf[:] = int(base.max_episode_length)
                    step_real(1)
                step_real(steps)
            except Exception as exc:  # a mutant that crashes is caught too
                failures.append(f"{name}: {type(exc).__name__}")
            finally:
                teardown()
            caught = len(failures) > before
            del failures[before:]
            print(f"{'mutant caught  ' if caught else 'MUTANT SURVIVED'} {name}", flush=True)
            if not caught:
                failures.append(f"mutant survived: {name}")

        def all_envs_ids(self, env_ids):
            c = self.visited_cfg
            if self.visited is None or self.visited.filled < c["min_fill"]:
                return env_ids[:0]
            return env_ids[torch.rand(env_ids.numel(), device=self.device) < c["p_visited"]]

        def set_ids(f):
            return lambda: setattr(ev.MultiResetManager, "_visited_reset_ids", f)

        restore_ids = set_ids(orig_ids)
        run_mutant("policy envs eligible", set_ids(all_envs_ids), restore_ids)

        buf = term.visited
        real_sample = buf.sample

        def off_by_one(n, generator=None):
            states, idx = real_sample(n, generator)
            return buf.at((idx + 1) % buf.filled), idx
        run_mutant("off-by-one slot", lambda: setattr(buf, "sample", off_by_one), lambda: setattr(buf, "sample", real_sample))

        def no_min_fill(self, env_ids):
            cand = env_ids[self.expert_mask[env_ids]]
            return cand[torch.rand(cand.numel(), device=self.device) < self.visited_cfg["p_visited"]]
        mf = vc["min_fill"]
        run_mutant("min_fill ignored", lambda: (set_ids(no_min_fill)(), vc.__setitem__("min_fill", 10**9)),
                   lambda: (restore_ids(), vc.__setitem__("min_fill", mf)))

        def late_call(self, env_, env_ids, *a, **k):  # the per-source success logged after the reset
            ev.MultiResetManager._log_success_by_source = lambda s, i: None
            try:
                hooked_call(self, env_, env_ids, *a, **k)
            finally:
                ev.MultiResetManager._log_success_by_source = recorded_log
            recorded_log(self, env_ids if env_ids is not None else torch.arange(N, device=dev))
        run_mutant("success logged after reset", lambda: setattr(ev.MultiResetManager, "__call__", late_call),
                   lambda: setattr(ev.MultiResetManager, "__call__", hooked_call), steps=200)
        ev.MultiResetManager.__call__ = orig_call
        ev.MultiResetManager._log_success_by_source = orig_log
    print(f"[test] pre-mutant failures: {n_ok}")
    print("ALL PASS" if not failures else f"{len(failures)} FAILURES", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
