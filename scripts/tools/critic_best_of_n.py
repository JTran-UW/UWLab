# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Best-of-N probe: roll out FlashSAC-RGB checkpoints acting with one policy sample, or the best / worst / a random one of
N policy samples under the (min of two) vision critic, from the same starting states; success per arm."""

import argparse
import sys

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", required=True)
p.add_argument("--agent", default="flashsac_cfg_entry_point")
p.add_argument("--checkpoints", required=True)
p.add_argument("--num_envs", type=int, default=128)
p.add_argument("--seed", type=int, default=3)
p.add_argument("--n", type=int, default=16)
p.add_argument("--arms", default="plain,best,worst,random")
p.add_argument("--out", default="")
p.add_argument("--grad_step", type=float, default=0.0, help="Move the policy mean this far (pre-squash L2 norm) along dQ/du before acting.")
p.add_argument("--actor_batch_stats", action="store_true", help="Act with the actor BatchNorm on batch statistics (training=True).")
p.add_argument("--feat_stats", action="store_true", help="Print the actor input statistics over the rollout vs its stored BatchNorm statistics.")
p.add_argument("--std_set", type=float, default=-1.0, help="Rescale the policy std to this mean per env (0 = mean action); <0 keeps it.")
p.add_argument("--appearance_stats", action="store_true", help="Bucket success / mean-action jitter by per-env object-vs-table colour contrast and side-camera brightness.")
AppLauncher.add_app_launcher_args(p)
args_cli, hydra_args = p.parse_known_args()
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import json
import os

import gymnasium as gym
import torch
from isaaclab_flashsac.wrapper import FlashSACVecEnvWrapper
from rsl_rl_flashsac.runners import OffPolicyRunner

import isaaclab_tasks  # noqa: F401
import uwlab_tasks  # noqa: F401
from uwlab_rl.flashsac import make_flashsac_env
from uwlab_rl.flashsac.expert_envs import attach_expert_envs, to_policy_space
from uwlab_tasks.utils.hydra import hydra_task_config


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs, env_cfg.seed = args_cli.num_envs, args_cli.seed
    agent_cfg.algorithm.replay_buffer_size = 4 * args_cli.num_envs
    agent_cfg.algorithm.buffer_min_length = args_cli.num_envs
    agent_cfg.algorithm.use_compile = False
    env = make_flashsac_env(gym.make(args_cli.task, cfg=env_cfg), FlashSACVecEnvWrapper, agent_cfg.clip_actions,
                            agent_cfg.action_bound, agent_cfg.action_bound_scale)
    runner = OffPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    alg, base = runner.alg, env.unwrapped
    attach_expert_envs(runner, env, args_cli.task, agent_cfg.device)
    cmd, H = base.command_manager.get_term("task_command"), int(base.max_episode_length)
    results = []

    def appearance():
        """Per env: sRGB distance insertive-table and receptive-table (drawn colours), textured flags, side brightness."""
        import warp as wp
        from isaaclab_newton.physics.newton_manager import NewtonManager

        term = base.event_manager.get_term_cfg("rtx_look").func
        names = list(base.event_manager.get_term_cfg("rtx_look").params.get("surfaces") or __import__(
            "uwlab_tasks.manager_based.manipulation.omnireset.mdp.rtx_look", fromlist=["RTX_SURFACES"]).RTX_SURFACES)
        colors = wp.to_torch(NewtonManager.get_model().shape_color)
        tex = wp.to_torch(term.renderers[0]._context.shape_texture_ids)
        c = {k: colors[term.shapes[names.index(k)][:, 0]].float() for k in ("insertive_object", "receptive_object", "table")}
        t = {k: tex[term.shapes[names.index(k)][:, 0]] >= 0 for k in c}
        side = base.scene["side_camera"].data.output["rgb"][..., :3].float().mean((1, 2, 3)) / 255.0
        return torch.stack([(c["insertive_object"] - c["table"]).norm(dim=-1), (c["receptive_object"] - c["table"]).norm(dim=-1),
                            t["insertive_object"].float(), t["receptive_object"].float(), t["table"].float(), side], dim=-1)

    def report(tag, end, app_sum, app_n, jit_sum, jit_n):
        app = app_sum / app_n.clamp_min(1)[:, None]
        jit = jit_sum / jit_n.clamp_min(1)
        contrast = torch.minimum(app[:, 0], app[:, 1])
        out = {}
        for name, key in (("contrast_min", contrast), ("side_brightness", app[:, 5])):
            q = torch.quantile(key, torch.tensor([0.25, 0.5, 0.75], device=key.device))
            bins = torch.bucketize(key, q)
            rows = [(int((bins == b).sum()), float(end[bins == b].float().mean()), float(jit[bins == b].mean())) for b in range(4)]
            out[name] = {"quartile_edges": [round(float(v), 3) for v in q], "n_success_jitter": rows}
            print(f"[appearance] {tag} by {name} (edges {[round(float(v), 3) for v in q]}): "
                  + " | ".join(f"Q{b + 1} n={r[0]} succ {r[1]:.3f} jit {r[2]:.4f}" for b, r in enumerate(rows)), flush=True)
        torch.save({"end": end.cpu(), "app": app.cpu(), "jit": jit.cpu()}, (args_cli.out or "appearance").replace(".json", "") + f"_{tag}.pt")
        return out
    n = args_cli.n
    for ck in args_cli.checkpoints.split(","):
        runner.load(ck, map_location=agent_cfg.device)
        for arm in args_cli.arms.split(","):
            torch.manual_seed(args_cli.seed)
            base.reset(seed=args_cli.seed)
            obs = env.get_observations().to(runner.device)
            B = base.num_envs
            succ, alive, hold = (torch.zeros(B, dtype=torch.bool, device=base.device) for _ in range(3))
            alive[:] = True
            end = torch.zeros(B, dtype=torch.bool, device=base.device)
            rew, spread, rng, gap, act_std = torch.zeros(B, device=base.device), [], [], [], []
            jit, jit_mu, prev_a, prev_mu = [], [], None, None
            abs_sum, sat_sum, act_n = torch.zeros(7, device=base.device), torch.zeros(7, device=base.device), 0.0
            gamma = float(agent_cfg.algorithm.gamma)
            disc_ret, disc_ent = torch.zeros(B, device=base.device), torch.zeros(B, device=base.device)
            q_hist, r_hist, e_hist, a_hist = [], [], [], []
            if args_cli.appearance_stats:
                app_sum, app_n = torch.zeros(B, 6, device=base.device), torch.zeros(B, device=base.device)
                jit_sum, jit_n = torch.zeros(B, device=base.device), torch.zeros(B, device=base.device)
            with torch.no_grad():
                for t in range(H):
                    f = alg._encode(obs, alg.encoder)
                    fa = f if getattr(alg, 'actor_encoder', None) is None else alg._encode(obs, alg.actor_encoder)
                    if args_cli.feat_stats:
                        if t == 0:
                            fs, fq, fn = torch.zeros_like(f[0], dtype=torch.float64), torch.zeros_like(f[0], dtype=torch.float64), 0
                        fs += f.double().sum(0); fq += (f.double() ** 2).sum(0); fn += f.shape[0]
                        if t == H - 1:
                            bn0 = [m for m in alg.actor.modules() if hasattr(m, "running_mean")][0]
                            mu = fs / fn; sd = (fq / fn - mu ** 2).clamp_min(1e-12).sqrt()
                            lag = (bn0.running_mean.double() - mu).abs() / sd
                            print(f"[feat_stats] {os.path.basename(ck)} {arm}: |stored mean - rollout mean| / rollout std: mean {float(lag.mean()):.3f} max {float(lag.max()):.3f}; "
                                  f"stored std / rollout std: mean {float((bn0.running_var.double().sqrt() / sd).mean()):.3f}", flush=True)
                    if args_cli.actor_batch_stats:
                        bn0 = [m for m in alg.actor.modules() if hasattr(m, "running_mean") and hasattr(m, "momentum")][0]
                        if t == 0:
                            lag = ((bn0.running_mean - f.mean(0)).abs() / f.std(0).clamp_min(1e-6))
                            print(f"[stats] actor input: |running_mean - batch_mean| / batch_std: mean {float(lag.mean()):.3f} max {float(lag.max()):.3f}; "
                                  f"running_std / batch_std: mean {float((bn0.running_var.sqrt() / f.std(0).clamp_min(1e-6)).mean()):.3f}", flush=True)
                        mean, std = alg.actor.get_mean_and_std(f, training=True)
                    else:
                        mean, std = alg.actor.get_mean_and_std(fa, training=False)
                    if args_cli.grad_step != 0:
                        with torch.enable_grad():
                            u = mean.detach().clone().float().requires_grad_(True)
                            qg = torch.minimum(*alg.critic.evaluate(f.detach(), torch.tanh(u), training=False)[0]).sum()
                            (g,) = torch.autograd.grad(qg, u)
                        mean = mean + args_cli.grad_step * g / g.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    if args_cli.std_set >= 0:
                        std = std * (args_cli.std_set / std.mean(-1, keepdim=True))
                    # N samples of the deployed policy, one critic value each
                    z = torch.randn(n, *mean.shape, device=mean.device)
                    cand = torch.tanh(mean + std * z)
                    q = torch.minimum(*alg.critic.evaluate(f.repeat(n, 1), cand.reshape(n * B, -1), training=False)[0]).view(n, B)
                    spread.append(q.std(0)[alive].mean()), rng.append((q.max(0)[0] - q.min(0)[0])[alive].mean()), act_std.append(std[alive].mean())
                    pick = {"plain": torch.zeros(B, dtype=torch.long, device=q.device), "best": q.argmax(0), "worst": q.argmin(0),
                            "random": torch.randint(n, (B,), device=q.device)}[arm]
                    a = cand[pick, torch.arange(B, device=q.device)]
                    z_sel = z[pick, torch.arange(B, device=q.device)]
                    u_sel = mean + std * z_sel
                    logp = (-0.5 * z_sel ** 2 - torch.log(std.clamp_min(1e-8)) - 0.9189385).sum(-1) - torch.log(1 - torch.tanh(u_sel) ** 2 + 1e-6).sum(-1)
                    disc_ent += (gamma ** t) * (-logp) * alive
                    q_hist.append(q[pick, torch.arange(B, device=q.device)].float()); e_hist.append(-logp.float()); a_hist.append(alive.clone())
                    mu_a = torch.tanh(mean)
                    if prev_a is not None and bool(alive.any()):
                        jit.append((a - prev_a).abs().mean(-1)[alive].mean()); jit_mu.append((mu_a - prev_mu).abs().mean(-1)[alive].mean())
                        if args_cli.appearance_stats:
                            jit_sum += (mu_a - prev_mu).abs().mean(-1) * alive; jit_n += alive.float()
                    if args_cli.appearance_stats:
                        app_sum += appearance() * alive[:, None]; app_n += alive.float()
                    prev_a, prev_mu = a, mu_a
                    if bool(alive.any()):
                        abs_sum += a[alive].abs().sum(0); sat_sum += (a[alive].abs() > 0.9).float().sum(0); act_n += float(alive.sum())
                    torch.manual_seed(1000 * args_cli.seed + t)
                    obs, r, d, _ = env.step(a)
                    obs = obs.to(runner.device)
                    d = d.bool().reshape(-1)
                    ok = cmd.orientation_aligned & cmd.position_aligned
                    rew += r.reshape(-1) * alive
                    disc_ret += (gamma ** t) * r.reshape(-1) * alive
                    r_hist.append(r.reshape(-1).float())
                    succ |= ok & alive & ~d
                    end = torch.where(alive & ~d, ok, end)  # aligned at the last live step
                    alive &= ~d
                    if not bool(alive.any()):
                        break
            # critic resolution: predicted Q(s_t, a_t) vs realized return-to-go (hard; soft adds alpha x entropy of later steps)
            Qh, Rh, Eh, Ah = (torch.stack(x) for x in (q_hist, r_hist, e_hist, a_hist))
            alpha_c = float(alg.temperature())
            G, S = torch.zeros(B, device=base.device), torch.zeros(B, device=base.device)
            Gs, Ss = torch.zeros_like(Rh), torch.zeros_like(Rh)
            for tt in range(Rh.shape[0] - 1, -1, -1):
                nxt_ent = Eh[tt + 1] * Ah[tt + 1] if tt + 1 < Rh.shape[0] else torch.zeros(B, device=base.device)
                G = (Rh[tt] + gamma * G) * Ah[tt]
                S = (Rh[tt] + gamma * (alpha_c * nxt_ent + S)) * Ah[tt]
                Gs[tt], Ss[tt] = G, S
            sel = Ah.bool()
            qv, sv, gv = Qh[sel], Ss[sel], Gs[sel]
            corr = float(torch.corrcoef(torch.stack([qv, sv]))[0, 1])
            binw = (alg.critic.max_v - alg.critic.min_v) / (alg.critic.num_bins - 1) if hasattr(alg.critic, "num_bins") else float("nan")
            critic_stats = dict(alpha=alpha_c, bin_width=float(binw), q_mean=float(qv.mean()), soft_return_mean=float(sv.mean()), hard_return_mean=float(gv.mean()),
                                bias_q_minus_soft=float((qv - sv).mean()), rmse_q_soft=float(((qv - sv) ** 2).mean().sqrt()), corr_q_soft=corr,
                                q_p01_p50_p99=[round(float(v), 3) for v in torch.quantile(qv[torch.randperm(qv.numel(), device=qv.device)[:200000]], torch.tensor([0.01, 0.5, 0.99], device=qv.device))],
                                start_q_mean=float(Qh[0].mean()), start_q_std=float(Qh[0].std()), start_soft_mean=float(Ss[0].mean()), start_soft_std=float(Ss[0].std()),
                                start_corr=float(torch.corrcoef(torch.stack([Qh[0], Ss[0]]))[0, 1]))
            print("[critic_res] " + os.path.basename(ck) + " " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in critic_stats.items()}), flush=True)
            m = float(succ.float().mean())
            out = dict(ckpt=os.path.basename(ck), arm=arm, n=n, envs=B, success_any=m, se=float((m * (1 - m) / B) ** 0.5), success_end=float(end.float().mean()), reward=float(rew.mean()),
                       q_std_among_samples=float(torch.stack(spread).mean()), q_range_among_samples=float(torch.stack(rng).mean()), policy_std=float(torch.stack(act_std).mean()),
                       action_jitter=float(torch.stack(jit).mean()), mean_action_jitter=float(torch.stack(jit_mu).mean()),
                       critic_resolution=critic_stats, discounted_return=float(disc_ret.mean()), discounted_entropy=float(disc_ent.mean()), alpha=float(alg.temperature()),
                       mean_abs_action=[round(float(v), 4) for v in abs_sum / max(act_n, 1.0)], frac_above_0p9=[round(float(v), 4) for v in sat_sum / max(act_n, 1.0)])
            if args_cli.appearance_stats:
                out["appearance"] = report(f"{os.path.basename(ck).replace('.pt', '')}_{arm}", end, app_sum, app_n, jit_sum, jit_n)
            print("[bon] " + json.dumps(out), flush=True)
            results.append(out)
    if args_cli.out:
        json.dump(results, open(args_cli.out, "w"), indent=1)
    os._exit(0)


if __name__ == "__main__":
    main()
