"""Stage 4 integration test (real env, no stubs): expert envs + visited resets + Success Guided Sampling.

Every reset call is hooked, and the sampler's sample/update and the monitor's success_update are recorded. Against the
test's own masks (expert = every k-th env, monitor = every m-th policy env), each call must satisfy:
  1. monitor envs are policy envs, disjoint from expert envs;
  2. SGS draws go to exactly the non-monitor, non-expert envs on the dataset path, which get the drawn states;
  3. SGS updates are exactly the finished policy (non-monitor) envs' (state id, success latch), in env order;
  4. monitor updates are exactly the finished monitor envs' (task id, success latch);
  5. visited resets still happen, on expert envs only;
  6. per-reset-type success updates (Metrics/task_k_success_rate) are exactly the finished training envs';
  7. the monitor_env / policy_env end-of-episode rolling means get exactly the finished monitor / training envs' values.
Mutants (each reverts one line and must be caught): monitors chosen as every m-th env, expert outcomes pushed to SGS,
expert envs drawing from SGS, expert envs in the per-reset-type metric, all training envs in the monitor metric.

usage: run_in_sif.sh scripts/reinforcement_learning/flashsac/test_sgs_expert_envs_env.py
    --task <...-SGS-ExpertEnvs-Visited-v0> --num_envs 64 --enable_cameras --checkpoint <ppo ckpt> <hydra overrides>
"""
import argparse
import inspect
import sys
import textwrap

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--agent", type=str, default="flashsac_cfg_entry_point")
parser.add_argument("--expert_env_every", type=int, default=4)
parser.add_argument("--monitor_every", type=int, default=4)
parser.add_argument("--p_visited", type=float, default=0.5)
parser.add_argument("--min_fill", type=int, default=500)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--forced_rounds", type=int, default=10)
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
from uwlab_tasks.utils.hydra import hydra_task_config  # noqa: E402

failures = []


def require(cond, msg):
    if not cond:
        failures.append(msg)
        if len(failures) <= 12:
            print(f"FAIL {msg}", flush=True)


def mutant_method(fn, old, new):
    """``fn`` (a MultiResetManager method) with one source line replaced, compiled in the events module's namespace."""
    name = fn.__name__
    src = textwrap.dedent(inspect.getsource(fn))
    assert src.count(old) == 1, f"mutant anchor not found in {name}: {old}"
    ns = {}
    exec(compile(src.replace(old, new), f"<mutant {name}>", "exec"), ev.__dict__, ns)
    return ns[name]


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    params = env_cfg.events.reset_from_reset_states.params
    params["expert_env_every"] = args_cli.expert_env_every
    params["visited"] = dict(params["visited"], p_visited=args_cli.p_visited, min_fill=args_cli.min_fill)
    params["sgs"] = dict(params["sgs"], uniform_monitor_every=args_cli.monitor_every)
    env = make_flashsac_env(gym.make(args_cli.task, cfg=env_cfg), FlashSACVecEnvWrapper, agent_cfg.clip_actions,
                            agent_cfg.action_bound, agent_cfg.action_bound_scale)
    base, dev, N = env.unwrapped, env.unwrapped.device, env.unwrapped.num_envs
    expert = load_expert_policy(env, args_cli.task, "rsl_rl_cfg_entry_point", args_cli.checkpoint, dev)
    term = base.event_manager.get_term_cfg("reset_from_reset_states").func
    latch_term = base.reward_manager.get_term_cfg("success_latch").func
    ar = torch.arange(N, device=dev)
    expert_envs = ar % args_cli.expert_env_every == 0
    monitor_envs = torch.zeros(N, dtype=torch.bool, device=dev)
    monitor_envs[ar[~expert_envs][:: args_cli.monitor_every]] = True

    # 1. masks (and the no-expert case reduces to the old every-m-th-env monitor set)
    old_formula = ar % args_cli.monitor_every == 0
    no_expert = torch.zeros(N, dtype=torch.bool, device=dev)
    no_expert[ar[:: args_cli.monitor_every]] = True
    require(torch.equal(no_expert, old_formula), "monitor rule without expert envs differs from the old formula")
    require(torch.equal(term.expert_mask, expert_envs), "expert mask")
    require(torch.equal(term.sgs_monitor, monitor_envs), f"monitor mask {term.sgs_monitor.nonzero().flatten().tolist()[:8]}..")
    require(not bool((term.sgs_monitor & term.expert_mask).any()), "monitor and expert envs overlap")
    print(f"[test] N={N} expert envs {int(expert_envs.sum())} monitor envs {int(monitor_envs.sum())} "
          f"(old formula would give {int(old_formula.sum())}, {int((old_formula & expert_envs).sum())} of them expert envs)", flush=True)

    rec = dict(sample=[], update=[], monitor=[], task=[], eoe_monitor=[], eoe_policy=[])
    cmd = base.command_manager.get_term("task_command")
    progress = base.reward_manager.get_term_cfg("progress_context").func
    real_task = term.success_monitor.success_update
    term.success_monitor.success_update = lambda i, v: (rec["task"].append((i.clone(), v.clone())), real_task(i, v))[1]
    for name, key in (("monitor_env", "eoe_monitor"), ("policy_env", "eoe_policy")):
        rm = term.split_success[name]
        rm.push = (lambda v, _k=key, _f=rm.push: (rec[_k].append(v.clone()), _f(v))[1])
    real_sample, real_update = term.sgs.sample, term.sgs.update
    real_monitor = term.monitor_success.success_update
    term.sgs.sample = lambda n, *a, **k: (lambda r: (rec["sample"].append(r.clone()), r)[1])(real_sample(n, *a, **k))
    term.sgs.update = lambda i, o: (rec["update"].append((i.clone(), o.clone())), real_update(i, o))[1]
    term.monitor_success.success_update = lambda i, v: (rec["monitor"].append((i.clone(), v.clone())), real_monitor(i, v))[1]
    calls = []
    orig_call = ev.MultiResetManager.__call__

    def hooked_call(self, env_, env_ids, *a, **k):
        ids = ar if env_ids is None else env_ids
        r = dict(ids=ids.clone(), finished=(base.episode_length_buf[ids] > 0).clone(), latch=latch_term.latch[ids].clone(),
                 state_pre=self.state_id[ids].clone(), task_pre=self.task_id[ids].clone(),
                 succ=progress.success[ids].clone(), eoe=cmd.metrics["end_of_episode_success_rate"][ids].clone(),
                 n=(len(rec["sample"]), len(rec["update"]), len(rec["monitor"]), len(rec["task"]),
                    len(rec["eoe_monitor"]), len(rec["eoe_policy"])))
        self.last_visited_reset = None
        orig_call(self, env_, env_ids, *a, **k)
        r["vis"] = self.last_visited_reset[0] if self.last_visited_reset is not None else ids[:0]
        r["state_post"] = self.state_id[ids].clone()
        calls.append(r)

    ev.MultiResetManager.__call__ = hooked_call
    stats = dict(calls=0, sgs_draws=0, sgs_updates=0, monitor_updates=0, visited=0, expert_dataset=0, task_updates=0,
                 eoe_monitor=0, eoe_policy=0)

    def check(r):
        ids, vis, n0 = r["ids"], r["vis"], r["n"]
        stats["calls"] += 1
        # 5. visited resets: expert envs only
        require(bool(expert_envs[vis].all()), f"visited reset on policy envs {vis[~expert_envs[vis]].tolist()}")
        stats["visited"] += vis.numel()
        # 2. SGS draws: exactly the dataset-path non-monitor, non-expert envs, which get the drawn states
        dpath = ~torch.isin(ids, vis)
        use = dpath & ~monitor_envs[ids] & ~expert_envs[ids]
        drawn = rec["sample"][n0[0]:]
        drawn = torch.cat(drawn) if drawn else ids[:0]
        require(drawn.numel() == int(use.sum()), f"{drawn.numel()} SGS draws for {int(use.sum())} policy envs")
        if drawn.numel() == int(use.sum()):
            require(torch.equal(r["state_post"][use], drawn), "policy envs did not get the SGS-drawn states")
        stats["sgs_draws"] += drawn.numel()
        stats["expert_dataset"] += int((dpath & expert_envs[ids]).sum())
        # 3. SGS updates: finished policy (non-monitor) envs, in env order
        push = r["finished"] & ~monitor_envs[ids] & ~expert_envs[ids]
        got = rec["update"][n0[1]:]
        got_ids = torch.cat([g[0] for g in got]) if got else ids[:0]
        got_out = torch.cat([g[1] for g in got]) if got else ids[:0].bool()
        require(torch.equal(got_ids, r["state_pre"][push]) and torch.equal(got_out.bool(), r["latch"][push].bool()),
                f"SGS updates {got_ids.numel()} != expected {int(push.sum())} finished policy envs")
        stats["sgs_updates"] += got_ids.numel()
        # 4. monitor updates: finished monitor envs
        watched = r["finished"] & monitor_envs[ids]
        got = rec["monitor"][n0[2]:]
        got_ids = torch.cat([g[0] for g in got]) if got else ids[:0]
        got_v = torch.cat([g[1] for g in got]) if got else ids[:0].float()
        require(torch.equal(got_ids, r["task_pre"][watched]) and torch.equal(got_v.float(), r["latch"][watched].float()),
                f"monitor updates {got_ids.numel()} != expected {int(watched.sum())} finished monitor envs")
        stats["monitor_updates"] += got_ids.numel()
        # 6. per-reset-type success: finished or not, every training env in the batch (as the term's success block)
        train = ~expert_envs[ids]
        got = rec["task"][n0[3]:]
        got_ids = torch.cat([g[0] for g in got]) if got else ids[:0]
        got_v = torch.cat([g[1] for g in got]) if got else ids[:0].float()
        require(torch.equal(got_ids, r["task_pre"][train]) and torch.equal(got_v.float(), r["succ"][train].float()),
                f"per-type success updates {got_ids.numel()} != expected {int(train.sum())} training envs")
        stats["task_updates"] += got_ids.numel()
        # 7. end-of-episode rolling means
        for key, sel in (("eoe_monitor", r["finished"] & monitor_envs[ids]), ("eoe_policy", r["finished"] & ~expert_envs[ids])):
            idx = {"eoe_monitor": 4, "eoe_policy": 5}[key]
            got = rec[key][n0[idx]:]
            got_v = torch.cat(got) if got else ids[:0].float()
            want = r["eoe"][sel].float()
            require(got_v.shape == want.shape and torch.allclose(got_v.float(), want), f"{key} pushes {got_v.numel()} != expected {int(sel.sum())}")
            stats[key] += got_v.numel()

    obs = env.get_observations()

    def run(n_steps, force_every=None):
        nonlocal obs
        for t in range(n_steps):
            if force_every and t % force_every == 0:  # time every env out: the reset runs inside env.step
                base.episode_length_buf[:] = int(base.max_episode_length)
            n = len(calls)
            obs, _, _, _ = env.step(to_policy_space(expert(obs.select("policy")), env.action_scale, env.action_bias))
            for r in calls[n:]:
                check(r)

    with torch.no_grad():
        run(args_cli.steps)
        run(args_cli.forced_rounds * 13, force_every=13)
        print(f"[test] {stats}", flush=True)
        require(stats["visited"] > 0, "no visited resets")
        require(stats["expert_dataset"] > 0, "no expert env took the dataset path")
        require(stats["sgs_updates"] > 0 and stats["monitor_updates"] > 0, "no SGS / monitor updates")
        require(stats["eoe_monitor"] > 0 and "Metrics/monitor_env_end_of_episode_success_rate" in term.last_log,
                "monitor end-of-episode metric not logged")
        logs = {k: round(v, 3) for k, v in term.last_log.items() if k.startswith(("Metrics/expert_env_from", "Metrics/policy_env", "Metrics/expert_env_end", "sgs/", "Metrics/uniform"))}
        print(f"[test] term log: {logs}", flush=True)
        n_ok = len(failures)

        # mutants: each reverts one line of the stage-4 change
        def run_mutant(name, setup, teardown):
            setup()
            before = len(failures)
            try:
                run(4 * 13, force_every=13)
            finally:
                teardown()
            caught = len(failures) > before
            del failures[before:]
            print(f"{'mutant caught  ' if caught else 'MUTANT SURVIVED'} {name}", flush=True)
            if not caught:
                failures.append(f"mutant survived: {name}")

        mon = term.sgs_monitor.clone()
        run_mutant("monitors = every m-th env (incl. expert envs)",
                   lambda: term.sgs_monitor.copy_(old_formula), lambda: term.sgs_monitor.copy_(mon))
        push_mut = mutant_method(ev.MultiResetManager._sgs_push_finished, "push = finished & ~monitor & ~self.expert_mask[env_ids]",
                                 "push = finished & ~monitor")
        orig_push = ev.MultiResetManager._sgs_push_finished
        run_mutant("expert outcomes pushed to SGS", lambda: setattr(ev.MultiResetManager, "_sgs_push_finished", push_mut),
                   lambda: setattr(ev.MultiResetManager, "_sgs_push_finished", orig_push))
        call_mut = mutant_method(orig_call, "use = ~self.sgs_monitor[env_ids] & ~self.expert_mask[env_ids]",
                                 "use = ~self.sgs_monitor[env_ids]")

        def mut_hooked(self, env_, env_ids, *a, **k):
            nonlocal orig_call
            saved, orig_call = orig_call, call_mut
            try:
                hooked_call(self, env_, env_ids, *a, **k)
            finally:
                orig_call = saved
        run_mutant("expert envs draw from SGS", lambda: setattr(ev.MultiResetManager, "__call__", mut_hooked),
                   lambda: setattr(ev.MultiResetManager, "__call__", hooked_call))
        task_mut = mutant_method(orig_call, "train = ~self.expert_mask[env_ids]  # training envs only (visited starts are expert envs)",
                                 "train = torch.ones_like(self.expert_mask[env_ids])")

        def task_hooked(self, env_, env_ids, *a, **k):
            nonlocal orig_call
            saved, orig_call = orig_call, task_mut
            try:
                hooked_call(self, env_, env_ids, *a, **k)
            finally:
                orig_call = saved
        run_mutant("expert envs in the per-reset-type metric", lambda: setattr(ev.MultiResetManager, "__call__", task_hooked),
                   lambda: setattr(ev.MultiResetManager, "__call__", hooked_call))
        orig_split = ev.MultiResetManager._log_split_success
        split_mut = mutant_method(orig_split, 'groups.append(("monitor_env", finished & self.sgs_monitor[env_ids]))',
                                  'groups.append(("monitor_env", finished & ~is_expert))')
        run_mutant("all training envs in the monitor metric", lambda: setattr(ev.MultiResetManager, "_log_split_success", split_mut),
                   lambda: setattr(ev.MultiResetManager, "_log_split_success", orig_split))
        ev.MultiResetManager.__call__ = orig_call
    print(f"[test] pre-mutant failures: {n_ok}")
    print("ALL PASS" if not failures else f"{len(failures)} FAILURES", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
