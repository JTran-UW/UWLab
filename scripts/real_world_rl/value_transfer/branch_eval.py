# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Value transfer under a dynamics gap: V_src(s) (frozen run5 critic) vs Monte Carlo returns from branches restored to s.

    source:   one stochastic run5 rollout of --steps steps (state 158); per step the full env snapshot, the side-camera
              frame and the V_src return distribution (mixture of Z_src(s, a) over a ~ pi_src) -> <out>/source.pt
    branch:   restore source states --states i:j into --branches envs each, roll pi_src (fresh noise) for --horizon steps
              with the time limit off, discounted returns -> <out>/branch_<i>_<j>.pt
    fidelity: restore one source state into 8 envs next to an un-restored copy and run all with the mean action;
              reports obs / pose divergence (the gate before branch runs)
    actions:  action-value transfer: at source states --states i:j[:stride], --cand candidate actions (mean, then
              1 / 2 sigma draws of pi_src); each gets --branches envs that take it, then follow pi_src for --horizon
              steps with policy noise shared across candidates (common random numbers); Q_src(s, a_k) (eval-mode critic)
              vs the Monte Carlo Q -> <out>/actions_<i>_<j>.pt

No physics randomization: every material / mass / sysid / OSC-gain / gripper-actuator event is pinned at the midpoint of
its training range (disabling them leaves out-of-range USD defaults and drops the newton_equality_solref setting, and the
policy then never inserts); the gap is pinned on top by the dynamics_gap event.
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

GAPS = {
    "none": [],
    "kp": ["env.events.dynamics_gap.params.osc_kp_xyz_scale=2.5", "env.events.dynamics_gap.params.osc_kp_rpy_scale=2.5"],
    "fric": ["env.events.dynamics_gap.params.peg_friction=3.5", "env.events.dynamics_gap.params.socket_friction=1.2"],
    "mass": ["env.events.dynamics_gap.params.peg_mass=2.0"],
}
# physics randomization pinned at the midpoint of each training range (newton_equality_solref is a fixed setting, kept)
_E = "env.events"
NO_RAND = [
    f"{_E}.robot_material.params.static_friction_range=[0.75,0.75]",
    f"{_E}.robot_material.params.dynamic_friction_range=[0.6,0.6]",
    f"{_E}.insertive_object_material.params.static_friction_range=[1.5,1.5]",
    f"{_E}.insertive_object_material.params.dynamic_friction_range=[1.4,1.4]",
    f"{_E}.receptive_object_material.params.static_friction_range=[0.4,0.4]",
    f"{_E}.receptive_object_material.params.dynamic_friction_range=[0.325,0.325]",
    f"{_E}.table_material.params.static_friction_range=[0.45,0.45]",
    f"{_E}.table_material.params.dynamic_friction_range=[0.35,0.35]",
    f"{_E}.randomize_robot_mass.params.mass_distribution_params=[1.0,1.0]",
    f"{_E}.randomize_insertive_object_mass.params.mass_distribution_params=[0.11,0.11]",
    f"{_E}.randomize_receptive_object_mass.params.mass_distribution_params=[1.0,1.0]",
    f"{_E}.randomize_table_mass.params.mass_distribution_params=[1.0,1.0]",
    f"{_E}.randomize_gripper_actuator_parameters.params.stiffness_distribution_params=[1.0,1.0]",
    f"{_E}.randomize_gripper_actuator_parameters.params.damping_distribution_params=[1.0,1.0]",
    f"{_E}.randomize_arm_sysid.params.scale_range=[1.0,1.0]",
    f"{_E}.randomize_arm_sysid.params.delay_range=[0,0]",
    f"{_E}.randomize_osc_gains.params.scale_range=[1.0,1.0]",
]
TASK = "OmniReset-Ur5eRobotiq2f85-RelCartesianOSC-Vision-FlashSAC-WristSide-Sysid-Aux-RGB-Real2SimV4-ArmJoints-VisRand4s-v0"

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["source", "branch", "fidelity", "actions"], required=True)
parser.add_argument("--gap", choices=list(GAPS), required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--out", required=True, help="Output directory (per gap).")
parser.add_argument("--steps", type=int, default=50)
parser.add_argument("--states", default="0:50", help="branch: source steps i:j")
parser.add_argument("--branches", type=int, default=128)
parser.add_argument("--horizon", type=int, default=400)
parser.add_argument("--vsrc_actions", type=int, default=32)
parser.add_argument("--fidelity_t", type=int, default=20)
parser.add_argument("--cand", type=int, default=8, help="actions: candidate actions per state")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--state_index", type=int, default=158)
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
args.enable_cameras = True
P = "env.events.reset_from_reset_states.params"
sys.argv = [sys.argv[0], "presets=newton_mjwarp,newton_renderer", "env.sim.physics.solver_cfg.njmax=400",
            "env.scene.insertive_object=peg", "env.scene.receptive_object=peghole", "env.rewards.ee_asset_distance=null",
            "env.rewards.dense_success_reward=null", "agent.algorithm.encoder_num_cameras=2",
            "agent.algorithm.encoder_width=0.55", "agent.algorithm.aux_group=", "agent.algorithm.policy_ema=0.0",
            f"{P}.reset_types=[ObjectAnywhereEEAnywhere]", f"{P}.probs=[1.0]", f"{P}.state_indices=[{args.state_index}]",
            "env.terminations.time_out=null", *NO_RAND, *GAPS[args.gap], *hydra_args]
simulation_app = AppLauncher(args).app

import time  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_flashsac.wrapper import FlashSACVecEnvWrapper  # noqa: E402
from rsl_rl_flashsac.runners import OffPolicyRunner  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
import uwlab_tasks  # noqa: E402, F401
from uwlab_rl.flashsac import make_flashsac_env  # noqa: E402
from uwlab_tasks.utils.hydra import hydra_task_config  # noqa: E402

GAMMA = 0.99


def term_tensors(term, n):
    """Per-env tensor attributes of a manager term (first dim == num_envs)."""
    return {k: v for k, v in vars(term).items() if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == n}


DELAY_BUFFERS = ("positions_delay_buffer", "velocities_delay_buffer", "efforts_delay_buffer")


def actuator_snapshot(robot, i, n):
    out = {}
    for name, act in robot.actuators.items():
        d = {"tensors": {k: v[i : i + 1].clone() for k, v in term_tensors(act, n).items()}}
        for b in DELAY_BUFFERS:
            if hasattr(act, b):
                db = getattr(act, b)
                cb = db._circular_buffer
                d[b] = {"lag": db._time_lags[i : i + 1].clone(), "pushes": cb._num_pushes[i : i + 1].clone(),
                        "buf": cb._buffer[:, i : i + 1].clone()}
        out[name] = d
    return out


def actuator_restore(robot, snaps, groups, n):
    ids = torch.cat(groups)
    for name, act in robot.actuators.items():
        cur = term_tensors(act, n)
        for k in snaps[0]["actuators"][name]["tensors"]:
            if k in cur:
                cur[k][ids] = torch.cat([s["actuators"][name]["tensors"][k].expand(len(g), *cur[k].shape[1:])
                                         for s, g in zip(snaps, groups)]).to(cur[k].dtype)
        for b in DELAY_BUFFERS:
            if b not in snaps[0]["actuators"][name]:
                continue
            db = getattr(act, b)
            cb = db._circular_buffer
            cat = lambda key: torch.cat([s["actuators"][name][b][key].expand(len(g), *s["actuators"][name][b][key].shape[1:])  # noqa: E731
                                         if key != "buf" else s["actuators"][name][b][key].expand(-1, len(g), *s["actuators"][name][b][key].shape[2:])
                                         for s, g in zip(snaps, groups)], dim=1 if key == "buf" else 0)
            db.set_time_lag(cat("lag").to(db._time_lags.device), ids.to(db._time_lags.device))
            cb._buffer[:, ids] = cat("buf")
            cb._num_pushes[ids] = cat("pushes")
            cb._need_reset = False


class Sim:
    def __init__(self, env_cfg, agent_cfg, num_envs):
        env_cfg.scene.num_envs = num_envs
        env_cfg.seed = args.seed
        agent_cfg.algorithm.expert_buffer_path = ""
        agent_cfg.algorithm.replay_buffer_size = 4 * num_envs
        agent_cfg.algorithm.buffer_min_length = num_envs
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vlm"))
        from nominal_visuals import nominal_visuals

        for line in nominal_visuals(env_cfg):
            print(f"[branch_eval] nominal visuals: {line}")
        self.env = make_flashsac_env(gym.make(TASK, cfg=env_cfg), FlashSACVecEnvWrapper, agent_cfg.clip_actions,
                                     agent_cfg.action_bound, agent_cfg.action_bound_scale)
        runner = OffPolicyRunner(self.env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(args.checkpoint, map_location=agent_cfg.device)
        self.alg = runner.alg
        self.alg.eval_mode()
        self.base = self.env.unwrapped
        self.n = num_envs
        self.dev = self.base.device
        self.robot = self.base.scene["robot"]
        # one step so lazily allocated buffers (actuator delay lines) exist before any restore
        self.env.step(torch.zeros(num_envs, self.env.num_actions, device=self.dev))
        self.env.reset()

    @torch.no_grad()
    def act(self, obs, mode="sample"):
        feat = self.alg._encode(obs, self.alg.encoder)
        mean, std = self.alg.actor.get_mean_and_std(feat, training=False)
        return torch.tanh(mean if mode == "mean" else mean + std * torch.randn_like(mean))

    @torch.no_grad()
    def vsrc(self, obs, k):
        """Mixture over a ~ pi_src and the critics of Z_src(s, a): (n, bins) probabilities, and E per critic (2, n)."""
        feat = self.alg._encode(obs, self.alg.encoder)
        mean, std = self.alg.actor.get_mean_and_std(feat, training=False)
        n = feat.shape[0]
        u = mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(k, *mean.shape, device=mean.device)
        qs, info = self.alg.critic.critic(feat.repeat(k, 1), torch.tanh(u).reshape(k * n, -1), False)
        probs = info["log_prob"].exp().view(qs.shape[0], k, n, -1).mean(1)  # (critics, n, bins)
        return probs.mean(0), qs.view(qs.shape[0], k, n).mean(1)

    def snapshot(self, i):
        """Everything needed to put another env into env i's state."""
        st = self.base.scene.get_state(is_relative=True)
        scene = {kind: {name: {k: v[i : i + 1].clone() for k, v in d.items()} for name, d in ents.items()}
                 for kind, ents in st.items()}
        am = self.base.action_manager
        terms = {name: {k: v[i : i + 1].clone() for k, v in term_tensors(t, self.n).items()}
                 for name, t in am._terms.items()}
        cmds = {name: {k: v[i : i + 1].clone() for k, v in term_tensors(t, self.n).items()}
                for name, t in self.base.command_manager._terms.items()}
        return {"scene": scene, "action": am._action[i : i + 1].clone(), "prev_action": am._prev_action[i : i + 1].clone(),
                "terms": terms, "commands": cmds, "episode_length": self.base.episode_length_buf[i : i + 1].clone(),
                "actuators": actuator_snapshot(self.robot, i, self.n)}

    def restore(self, snaps, groups):
        """snaps[g] into env ids groups[g] (all groups in one reset_to); returns fresh observations."""
        ids = torch.cat(groups)
        rep = lambda key_fn: torch.cat([key_fn(s).expand(len(g), *key_fn(s).shape[1:]) for s, g in zip(snaps, groups)])  # noqa: E731
        scene = {kind: {name: {k: rep(lambda s, kind=kind, name=name, k=k: s["scene"][kind][name][k]) for k in d}
                        for name, d in ents.items()} for kind, ents in snaps[0]["scene"].items()}
        self.base.reset_to(scene, ids.to(self.dev), is_relative=True)
        am = self.base.action_manager
        am._action[ids] = rep(lambda s: s["action"])
        am._prev_action[ids] = rep(lambda s: s["prev_action"])
        self.base.episode_length_buf[ids] = rep(lambda s: s["episode_length"])
        for mgr, key in ((am._terms, "terms"), (self.base.command_manager._terms, "commands")):
            for name, t in mgr.items():
                cur = term_tensors(t, self.n)
                for k in snaps[0][key][name]:
                    if k in cur:
                        cur[k][ids] = rep(lambda s, name=name, k=k, key=key: s[key][name][k]).to(cur[k].dtype)
        actuator_restore(self.robot, snaps, groups, self.n)
        # the render context syncs scene state once per physics step; a restore is not a step
        rc = getattr(self.base.sim, "render_context", None)
        if rc is not None:
            rc._last_scene_state_step = None
        for sensor in self.base.scene.sensors.values():
            sensor.update(0.0, force_recompute=True)
        self.base.obs_buf = self.base.observation_manager.compute()
        return self.env.get_observations()


def side_frame(obs):
    img = obs["image"][0, :3].float()
    return img.permute(1, 2, 0).clamp(0, 255).byte().cpu()


@hydra_task_config(TASK, "flashsac_cfg_entry_point")
def main(env_cfg, agent_cfg):
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    if args.mode == "source":
        sim = Sim(env_cfg, agent_cfg, 1)
        obs = sim.env.get_observations()
        rec = {"snaps": [], "frames": [], "obs": [], "vsrc_probs": [], "vsrc_q": [], "reward": [], "actions": [], "gap": args.gap,
               "bins": torch.linspace(sim.alg.critic.min_v, sim.alg.critic.max_v, sim.alg.critic.num_bins)}
        for t in range(args.steps):
            rec["snaps"].append(sim.snapshot(0))
            rec["frames"].append(side_frame(obs))
            rec["obs"].append({k: v.clone().cpu() for k, v in obs.items()})
            p, q = sim.vsrc(obs, args.vsrc_actions)
            rec["vsrc_probs"].append(p[0].cpu())
            rec["vsrc_q"].append(q[:, 0].cpu())
            a = sim.act(obs)
            rec["actions"].append(a.clone().cpu())
            obs, rew, dones, _ = sim.env.step(a)
            rec["reward"].append(float(rew[0]))
            assert not bool(dones[0]), f"source episode ended at step {t}"
        torch.save(rec, os.path.join(args.out, "source.pt"))
        print(f"[branch_eval] source: {args.steps} steps, return so far {sum(rec['reward']):.3f}, "
              f"E[V_src] t0 {float((rec['vsrc_probs'][0] * rec['bins']).sum()):.3f}", flush=True)
        return

    src = torch.load(os.path.join(args.out, "source.pt"), weights_only=False)
    if args.mode == "fidelity":
        n = 9
        sim = Sim(env_cfg, agent_cfg, n)
        snap = src["snaps"][args.fidelity_t]
        ref = torch.zeros(1, dtype=torch.long)
        obs = sim.restore([snap], [torch.arange(n)])
        d0 = {k: float((obs[k][1:] - obs[k][:1]).abs().max()) for k in obs.keys()}
        dsrc = {k: float((obs[k][:1].cpu() - src["obs"][args.fidelity_t][k]).abs().max()) for k in obs.keys()}
        print(f"[fidelity] after restore: max |obs_k - obs_0| {d0}; restored vs recorded source obs {dsrc}", flush=True)
        rec_img = src["obs"][args.fidelity_t]["image"]
        for nm, sl in (("side", slice(0, 3)), ("wrist", slice(3, 6))):
            print(f"[fidelity] {nm}: clone spread max {float((obs['image'][1:, sl] - obs['image'][:1, sl]).abs().max()):.0f}, "
                  f"vs recorded mean/max {float((obs['image'][:, sl].cpu() - rec_img[:, sl]).abs().mean()):.2f}/"
                  f"{float((obs['image'][:, sl].cpu() - rec_img[:, sl]).abs().max()):.0f}", flush=True)
        for _ in range(2):
            rc = sim.base.sim.render_context
            rc._last_scene_state_step = None
            for sensor in sim.base.scene.sensors.values():
                sensor.update(0.0, force_recompute=True)
            o2 = sim.base.observation_manager.compute()["image"]
            print(f"[fidelity] re-render: clone spread {float((o2[1:] - o2[:1]).abs().max()):.0f}, vs recorded mean "
                  f"{float((o2.cpu() - rec_img).abs().mean()):.2f}", flush=True)
        # open-loop replay of the source's recorded actions: restored envs must reproduce the recorded observations
        T = min(args.fidelity_t + 10, len(src["actions"]))
        for t in range(args.fidelity_t, T):
            obs, rew, _, _ = sim.env.step(src["actions"][t].to(sim.dev).expand(n, -1))
            rec_obs = src["obs"][t + 1] if t + 1 < len(src["obs"]) else None
            if rec_obs is not None:
                dv = float((obs["vision_state"][:1].cpu() - rec_obs["vision_state"]).abs().max())
                di = float((obs["image"][:1].cpu() - rec_obs["image"]).abs().mean())
                cs = float((obs["vision_state"][1:] - obs["vision_state"][:1]).abs().max())
                ci = obs["image"][1:] - obs["image"][:1]
                print(f"[fidelity] replay t={t + 1}: |vision_state - recorded| max {dv:.2e}, |image - recorded| mean "
                      f"{di:.2f}/255, reward {float(rew[0]):+.4f} vs recorded {src['reward'][t]:+.4f} | clone spread: "
                      f"vision_state {cs:.1e}, image mean/max {float(ci.abs().mean()):.2f}/{float(ci.abs().max()):.0f}", flush=True)
        obs = sim.restore([snap], [torch.arange(n)])
        robot = sim.base.scene["robot"]
        peg = sim.base.scene["insertive_object"]
        for step in range(1, 161):
            obs, _, dones, _ = sim.env.step(sim.act(obs, "mean"))
            if step in (1, 10, 50, 160):
                jp = robot.data.joint_pos.torch
                pp = peg.data.root_pose_w.torch[:, :3] - sim.base.scene.env_origins
                print(f"[fidelity] step {step:3d}: max joint |dq| across clones {float((jp - jp[:1]).abs().max()):.2e} rad, "
                      f"peg pos spread {float((pp - pp[:1]).norm(dim=-1).max()) * 1000:.3f} mm, done {int(dones.sum())}",
                      flush=True)
        return

    if args.mode == "actions":
        parts = [int(x) for x in args.states.split(":")]
        i, j, stride = parts[0], min(parts[1], len(src["snaps"])), (parts[2] if len(parts) > 2 else 1)
        K, B, H = args.cand, args.branches, args.horizon
        scale = torch.tensor([0.0] + [1.0] * ((K - 1) // 2) + [2.0] * (K - 1 - (K - 1) // 2))
        sim = Sim(env_cfg, agent_cfg, K * B)
        groups = [torch.arange(k * B, (k + 1) * B) for k in range(K)]
        res = {"states": [], "q_src": [], "q_src_critics": [], "mc": [], "scale": scale, "cand": [], "horizon": H,
               "gamma": GAMMA, "gap": args.gap}
        out_path = os.path.join(args.out, f"actions_{i}_{j}.pt")
        if os.path.exists(out_path):  # requeue: keep finished states
            res = torch.load(out_path, weights_only=False)
        for t in range(i, j, stride):
            if t in res["states"]:
                continue
            obs = sim.restore([src["snaps"][t]] * K, groups)
            with torch.no_grad():
                feat = sim.alg._encode(obs, sim.alg.encoder)[:1]
                mean, std = sim.alg.actor.get_mean_and_std(feat, training=False)
                z = torch.randn(K, mean.shape[-1], device=mean.device) * scale.to(mean.device).unsqueeze(1)
                cand = torch.tanh(mean + std * z)  # (K, A)
                qs, _ = sim.alg.critic.critic(feat.expand(K, -1), cand, False)  # (critics, K), eval-mode BN
            ret = torch.zeros(K * B, device=sim.dev)
            alive = torch.ones(K * B, dtype=torch.bool, device=sim.dev)
            a = cand.repeat_interleave(B, dim=0)
            t0 = time.time()
            for k in range(H):
                if k > 0:
                    with torch.no_grad():
                        f = sim.alg._encode(obs, sim.alg.encoder)
                        m, sd = sim.alg.actor.get_mean_and_std(f, training=False)
                        zn = torch.randn(B, m.shape[-1], device=m.device).repeat(K, 1)  # shared across candidates
                        a = torch.tanh(m + sd * zn)
                obs, rew, dones, _ = sim.env.step(a)
                ret += alive * (GAMMA ** k) * rew
                alive &= ~dones.bool()
            mc = ret.view(K, B).cpu()
            res["states"].append(t)
            res["q_src"].append(qs.mean(0).cpu())
            res["q_src_critics"].append(qs.cpu())
            res["mc"].append(mc)
            res["cand"].append(cand.cpu())
            qm, qsrc = mc.mean(1), qs.mean(0).cpu()
            rk = lambda x: x.argsort().argsort().float()  # noqa: E731
            rho = float(torch.corrcoef(torch.stack([rk(qsrc), rk(qm)]))[0, 1])
            h = mc[:, : B // 2].mean(1), mc[:, B // 2:].mean(1)
            rel = float(torch.corrcoef(torch.stack([rk(h[0]), rk(h[1])]))[0, 1])
            print(f"[actions] t={t:2d}: MC Q by cand {' '.join(f'{v:5.2f}' for v in qm.tolist())} | Q_src "
                  f"{' '.join(f'{v:5.2f}' for v in qsrc.tolist())} | spearman(Q_src, MC) {rho:+.2f} | MC split-half "
                  f"{rel:+.2f} | {K * B * H / (time.time() - t0):.0f} env-steps/s", flush=True)
            torch.save(res, out_path)
        return

    i, j = (int(x) for x in args.states.split(":"))
    j = min(j, len(src["snaps"]))
    B, H = args.branches, args.horizon
    S = j - i
    sim = Sim(env_cfg, agent_cfg, S * B)
    groups = [torch.arange(k * B, (k + 1) * B) for k in range(S)]
    obs = sim.restore([src["snaps"][t] for t in range(i, j)], groups)
    ret = torch.zeros(S * B, device=sim.dev)
    alive = torch.ones(S * B, dtype=torch.bool, device=sim.dev)
    t0 = time.time()
    for k in range(H):
        obs, rew, dones, _ = sim.env.step(sim.act(obs))
        ret += alive * (GAMMA ** k) * rew
        alive &= ~dones.bool()
        if k % 50 == 49:
            print(f"[branch_eval] {k + 1}/{H} steps, {S * B * (k + 1) / (time.time() - t0):.0f} env-steps/s, "
                  f"alive {float(alive.float().mean()):.3f}", flush=True)
    out = {"states": list(range(i, j)), "returns": ret.view(S, B).cpu(), "alive": alive.view(S, B).cpu(),
           "horizon": H, "gamma": GAMMA, "env_steps_per_s": S * B * H / (time.time() - t0)}
    torch.save(out, os.path.join(args.out, f"branch_{i}_{j}.pt"))
    for s, r in zip(out["states"], out["returns"]):
        p = src["vsrc_probs"][s]
        print(f"[branch_eval] t={s:2d}: E[V_src] {float((p * src['bins']).sum()):6.3f} | MC mean {float(r.mean()):6.3f} "
              f"std {float(r.std()):.3f}", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
