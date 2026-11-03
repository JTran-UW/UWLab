"""Integration test of expert envs on the real env + algorithm (no stubs): every step checks that the expert envs'
actions equal an independent recomputation of the PPO expert, that the env executes exactly those actions, that the
replay buffer stores the executed actions, and that the privileged obs group is never stored. At the end the split
policy/expert success metrics are checked against an independent recomputation, and the expert envs' real success
is reported. Runs act_random for the first steps, then act.

usage: run_in_sif.sh scripts/reinforcement_learning/flashsac/test_expert_envs_env.py --task <ExpertEnvs task> \
    --num_envs 512 --enable_cameras --steps 340 <hydra overrides incl. agent.algorithm.expert_policy_checkpoint=...>
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--steps", type=int, default=340)
parser.add_argument("--random_steps", type=int, default=20)
parser.add_argument("--agent", type=str, default="flashsac_cfg_entry_point")
AppLauncher.add_app_launcher_args(parser)
if not any("--enable_cameras" in a.option_strings for a in parser._actions):
    parser.add_argument("--enable_cameras", action="store_true", default=False)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import os  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
import uwlab_tasks  # noqa: E402, F401
from isaaclab_flashsac.wrapper import FlashSACVecEnvWrapper  # noqa: E402
from rsl_rl_flashsac.runners import OffPolicyRunner  # noqa: E402
from uwlab_rl.flashsac import make_flashsac_env  # noqa: E402
from uwlab_rl.flashsac.expert_envs import attach_expert_envs, to_policy_space  # noqa: E402
from uwlab_tasks.utils.hydra import hydra_task_config  # noqa: E402

failures = []


def require(cond, msg):
    if not cond:
        failures.append(msg)
        print(f"FAIL {msg}", flush=True)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed
    dev = env_cfg.sim.device
    agent_cfg.device = dev
    env = make_flashsac_env(gym.make(args_cli.task, cfg=env_cfg), FlashSACVecEnvWrapper, agent_cfg.clip_actions,
                            agent_cfg.action_bound, agent_cfg.action_bound_scale)
    log_dir = "/workspace/uwlab/logs/test_expert_envs"
    runner = OffPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=dev)
    attach_expert_envs(runner, env, args_cli.task, dev)
    alg, base = runner.alg, env.unwrapped
    term = base.event_manager.get_term_cfg("reset_from_reset_states").func
    cmd = base.command_manager.get_term("task_command")
    N = env.num_envs
    every = int(env_cfg.events.reset_from_reset_states.params["expert_env_every"])
    ids = term.expert_mask.nonzero().flatten()
    is_expert = term.expert_mask
    require(torch.equal(ids, torch.arange(0, N, every, device=ids.device)), "expert env ids != every k-th env")
    require(alg.expert_env_ids is not None and torch.equal(alg.expert_env_ids, ids), "algorithm mask != reset-event mask")
    rb = alg.replay_buffer
    require(alg.expert_obs_group not in rb._store_groups, f"privileged group stored: {rb._store_groups}")
    require(alg.expert_buffer is None, "a fixed expert buffer is loaded")
    print(f"[test] N={N} expert envs={ids.numel()} store_groups={rb._store_groups} scale={env.action_scale.tolist()} "
          f"bias={env.action_bias.tolist()}", flush=True)

    obs = env.get_observations()
    pushed = {"policy_env": [], "expert_env": []}  # independent recomputation of what the reset event pushes
    true_succ = {"policy_env": [], "expert_env": []}  # finished-episode success read right after the episode ends
    seen_log, clip, hist, n_log_checks, stale_match = None, [], [], 0, 0
    n_step = rb._n_step  # the buffer writes step t - (n_step - 1)'s transition after step t
    for t in range(args_cli.steps):
        actions = alg.act_random(obs) if t < args_cli.random_steps else alg.act(obs)
        with torch.no_grad():
            env_expert = alg.expert_policy(obs.select(alg.expert_obs_group)[ids])
        want = to_policy_space(env_expert, env.action_scale, env.action_bias)
        require(torch.equal(actions[ids], want), f"step {t}: expert rows != recomputed expert actions "
                f"(max diff {(actions[ids] - want).abs().max().item():.3g})")
        clip.append(alg.expert_clip_fraction.item())
        m_prev = cmd.metrics["end_of_episode_success_rate"].clone()
        len_prev = base.episode_length_buf.clone()
        start = rb._current_idx
        pre_log = {k: v for k, v in term.last_log.items() if "env_end_of_episode" in k}
        next_obs, rew, dones, extras = env.step(actions)
        done = dones.reshape(-1).bool()
        # ActionManager.reset zeroes the action of envs reset this step: compare the envs that did not reset
        executed, keep = base.action_manager.action, ~done
        keep_exp = keep[ids]
        lo, hi = env.action_bias - env.action_scale, env.action_bias + env.action_scale
        require(torch.allclose(executed[ids][keep_exp], torch.max(torch.min(env_expert, hi), lo)[keep_exp], atol=1e-4),
                f"step {t}: executed expert-env action != expert action clipped to the bounds")
        require(torch.allclose(executed[keep], (env.action_bias + env.action_scale * actions.clamp(-1, 1))[keep], atol=1e-5),
                f"step {t}: executed actions != wrapper map of the chosen actions")
        hist.append(actions.float().clone())
        alg.process_env_step(next_obs, rew, dones, extras)
        if t < n_step - 1:
            require(rb._num_in_buffer == 0, f"step {t}: buffer written before the n-step window filled")
        else:
            rows = (start + torch.arange(N, device=rb._actions.device)) % rb._max_length
            stored = rb._actions[rows].to(actions.device)
            require(torch.equal(stored, hist[t - (n_step - 1)]),
                    f"step {t}: stored actions != actions executed at step {t - (n_step - 1)}")
            require(torch.equal(stored[ids], hist[t - (n_step - 1)][ids]), f"step {t}: stored expert rows wrong")
            stale_match += int(torch.equal(stored, hist[t]))
        if done.any():  # Isaac Lab rebuilt extras["log"]: the curriculum term emitted last_log as of before this reset
            log = base.extras.get("log", {})
            got = {k.removeprefix("Curriculum/reset_event_log/"): v for k, v in log.items() if "env_end_of_episode" in k}
            require(got == pre_log, f"step {t}: logged split metrics {got} != reset event's pre-reset values {pre_log}")
            n_log_checks += int(bool(pre_log))
        for name, sel in (("policy_env", done & ~is_expert), ("expert_env", done & is_expert)):
            pushed[name] += m_prev[sel & (len_prev > 0)].tolist()
            true_succ[name] += cmd.metrics["end_of_episode_success_rate"][sel].tolist()
        log = base.extras.get("log", {})
        if "Curriculum/reset_event_log/Metrics/expert_env_end_of_episode_success_rate" in log:
            seen_log = (t, {k: v for k, v in log.items() if "env_end_of_episode" in k})
        obs = next_obs

    for name in ("policy_env", "expert_env"):
        rm = term.split_success[name]
        window = rm.ring.numel()
        hist = pushed[name][-window:]
        want = sum(hist) / len(hist) if hist else None
        got = rm.mean()
        require((got is None and want is None) or abs(got - want) < 1e-6,
                f"{name} rolling success {got} != independent {want} (window {window}, {len(pushed[name])} pushed)")
        ts = true_succ[name]
        print(f"[test] {name}: {len(ts)} finished episodes, true success {sum(ts) / max(len(ts), 1):.3f}; "
              f"logged rolling metric {got}", flush=True)
    require(seen_log is not None, "split metrics never reached extras['log'] via reset_event_log")
    require(n_log_checks > 0, "no reset step with logged split metrics was checked")
    require(stale_match == 0, f"replay check is vacuous: stored rows matched the current step's actions {stale_match}x")
    print(f"[test] n_step={n_step}; replay rows checked for {args_cli.steps - n_step + 1} steps; "
          f"logged-metric checks at {n_log_checks} reset steps", flush=True)
    print(f"[test] split metrics in extras['log'] (step {seen_log[0] if seen_log else None}): "
          f"{seen_log[1] if seen_log else None}", flush=True)
    print(f"[test] expert action clip fraction: mean {sum(clip) / len(clip):.4f}", flush=True)
    es = true_succ["expert_env"]
    require(len(es) > 0 and sum(es) / len(es) > 0.85, "expert envs do not succeed like the expert (want > 0.85)")
    print("ALL PASS" if not failures else f"{len(failures)} FAILURES", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
