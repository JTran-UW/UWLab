# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate an RSL-RL checkpoint and record its rollouts as a FlashSAC expert buffer.

Transitions go through the FlashSAC env wrapper (true final obs on time-outs) and FlashSAC's ``TorchUniformBuffer``
(n-step returns at insertion, raw rewards), using ``n_steps`` / ``gamma`` / obs groups from the task's
``flashsac_cfg_entry_point``. Load the output with ``uwlab_rl.flashsac.FlashSACDemo``.
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True, help="RSL-RL checkpoint (model_*.pt).")
parser.add_argument("--expert_agent", type=str, default="rsl_rl_cfg_entry_point", help="Expert's agent cfg entry point.")
parser.add_argument("--fs_agent", type=str, default="flashsac_cfg_entry_point", help="FlashSAC cfg defining the buffer.")
parser.add_argument("--obs_dtype", type=str, default=None, help="Buffer obs dtype: one for all groups (float16) or per group (image=uint8).")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--num_steps", type=int, default=200, help="Vector-env steps to record (num_envs per step).")
parser.add_argument("--eval_only", action="store_true", help="Only report success; record nothing.")
parser.add_argument("--num_episodes", type=int, default=4096, help="Episodes to finish with --eval_only.")
parser.add_argument("--output", type=str, default=None, help="Output .pt (required unless --eval_only).")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--flashsac_checkpoint", type=str, default=None,
                    help="Act with this FlashSAC(-RGB) checkpoint's actor instead of --checkpoint: one plain Gaussian sample "
                         "tanh(mean + std * eps) per step on its own actor encoder (own-policy prior data).")
parser.add_argument("--buffer_device", type=str, default=None, help="Buffer storage device (default: env device).")
AppLauncher.add_app_launcher_args(parser)
# Isaac Lab 3.0 reads ``enable_cameras`` from the launcher args but no longer registers the flag
if not any("--enable_cameras" in a.option_strings for a in parser._actions):
    parser.add_argument("--enable_cameras", action="store_true", default=False, help="Enable camera sensors.")
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
if not args.eval_only and args.output is None:
    parser.error("--output is required unless --eval_only")
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import importlib.metadata as metadata  # noqa: E402
import os  # noqa: E402
import torch  # noqa: E402

from isaaclab_flashsac.wrapper import FlashSACVecEnvWrapper  # noqa: E402
from uwlab_rl.flashsac import make_flashsac_env  # noqa: E402
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from uwlab_rl.flashsac.storage import PerGroupDtypeTorchUniformBuffer, parse_storage_dtypes  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from uwlab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import uwlab_tasks  # noqa: E402, F401


@hydra_task_config(args.task, args.fs_agent)
def main(env_cfg, fs_cfg):
    # hydra resolves presets (e.g. presets=newton_mjwarp) and env.* overrides into env_cfg
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device or env_cfg.sim.device
    env_cfg.seed = args.seed
    env = gym.make(args.task, cfg=env_cfg)
    # the FlashSAC action interface: clamp(a, -1, 1) * scale
    env = make_flashsac_env(env, FlashSACVecEnvWrapper, None, fs_cfg.action_bound, fs_cfg.action_bound_scale)
    base_env = env.unwrapped
    dev = base_env.device

    fs_alg = None
    if args.flashsac_checkpoint:
        from rsl_rl_flashsac.runners import OffPolicyRunner as FlashSACRunner

        run_cfg = fs_cfg.copy() if hasattr(fs_cfg, "copy") else fs_cfg
        run_cfg.algorithm.expert_buffer_path = ""
        run_cfg.algorithm.replay_buffer_size = 4 * args.num_envs
        run_cfg.algorithm.buffer_min_length = args.num_envs
        fs_runner = FlashSACRunner(env, run_cfg.to_dict(), log_dir=None, device=dev)
        fs_runner.load(args.flashsac_checkpoint, map_location=dev)
        fs_alg = fs_runner.alg
        print(f"[collect] acting with FlashSAC checkpoint {args.flashsac_checkpoint} (plain actor samples)", flush=True)

        def policy(o):
            feat = fs_alg._encode(o, fs_alg.policy_encoder)
            mean, std = fs_alg.actor.get_mean_and_std(feat, training=False)
            return torch.tanh(mean + std * torch.randn_like(mean)) * env.action_scale
    expert_cfg = load_cfg_from_registry(args.task, args.expert_agent)
    if fs_alg is not None:
        pass
    elif expert_cfg.class_name == "OffPolicyRunner":
        # rsl_rl SAC is not in the pinned rsl_rl (uw-v5.4.2); it needs the off-policy branch
        from rsl_rl.runners import OffPolicyRunner

        # inference only: a token replay buffer (the training one would hold every obs group, images included)
        expert_cfg.algorithm.replay_buffer_size = 2 * args.num_envs
        runner = OffPolicyRunner(env, expert_cfg.to_dict(), log_dir=None, device=dev)
        runner.load(args.checkpoint, load_cfg={"actor": True})
    else:
        expert_cfg = handle_deprecated_rsl_rl_cfg(expert_cfg, metadata.version("rsl-rl-lib"))
        runner = OnPolicyRunner(env, expert_cfg.to_dict(), log_dir=None, device=dev)
        runner.load(args.checkpoint)
    if fs_alg is None:
        policy = runner.get_inference_policy(device=dev)
    # experts act in env units; FlashSAC stores policy actions, which the wrapper applies as clamp(a, -1, 1) * scale
    action_scale = env.action_scale
    cmd = base_env.command_manager.get_term("task_command") if "task_command" in base_env.command_manager.active_terms else None
    if cmd is None:
        from uwlab_tasks.manager_based.manipulation.push_t.mdp import maniskill

    obs = env.get_observations()
    buffer = None
    if not args.eval_only:
        groups = set(fs_cfg.obs_groups["actor"]) | set(fs_cfg.obs_groups["critic"])
        # the aux state-prediction targets are stored too (FlashSACRGB's aux_group)
        aux_group = getattr(fs_cfg.algorithm, "aux_group", "")
        groups = sorted(groups | ({aux_group} if aux_group else set()))
        buffer = PerGroupDtypeTorchUniformBuffer(
            obs=obs,
            num_actions=env.num_actions,
            n_step=fs_cfg.algorithm.n_steps,
            gamma=fs_cfg.algorithm.gamma,
            max_length=args.num_envs * args.num_steps,
            min_length=1,
            sample_batch_size=1,
            device=args.buffer_device or dev,
            obs_storage_dtype=parse_storage_dtypes(args.obs_dtype),
            store_groups=groups,
        )

    ep_len = torch.zeros(args.num_envs, device=dev)
    once = torch.zeros(args.num_envs, dtype=torch.bool, device=dev)
    first_succ = torch.zeros(args.num_envs, device=dev)
    n_ep = n_succ = 0
    lens_succ = []
    step = 0
    n_clipped = n_components = 0
    while (step < args.num_steps) if buffer is not None else (n_ep < args.num_episodes):
        with torch.inference_mode():
            raw = policy(obs) / action_scale
            actions = raw.clamp(-1.0, 1.0)
            n_clipped += int((raw != actions).sum())
            n_components += raw.numel()
        next_obs, rew, dones, extras = env.step(actions)
        # success_once per episode (also for tasks where success does not terminate); read before the reset
        # inside step() would hide it, so use the success term's pre-reset value when it terminates
        if cmd is not None:
            success = cmd.orientation_aligned & cmd.position_aligned
        else:
            success = maniskill.intersection_success(base_env) | base_env.termination_manager.get_term("success")
        ep_len += 1
        done_ids = dones.bool()
        n_ep += int(done_ids.sum())
        first_succ = torch.where(success & ~once, ep_len, first_succ)
        once |= success
        n_succ += int((once & done_ids).sum())
        lens_succ.append(first_succ[once & done_ids].clone())
        ep_len[done_ids] = 0
        once[done_ids] = False

        if buffer is not None:
            time_outs = extras["time_outs"].float().reshape(-1)
            mask = time_outs.bool()
            # the wrapper only provides time_outs_obs after the first reset, as FlashSAC.process_env_step allows
            if "time_outs_obs" in extras:
                true_next = TensorDict(
                    {
                        k: torch.where(mask.view(-1, *[1] * (next_obs[k].ndim - 1)), extras["time_outs_obs"][k], next_obs[k])
                        for k in next_obs.keys()
                    },
                    batch_size=next_obs.batch_size,
                )
            else:
                true_next = next_obs
            dones_f = dones.float().reshape(-1)
            buffer.add(
                {
                    "observation": obs,
                    "action": actions,
                    "reward": rew.reshape(-1),
                    "terminated": (dones_f - time_outs).clamp(min=0.0),
                    "truncated": time_outs,
                    "next_observation": true_next,
                }
            )
        obs = next_obs
        step += 1

    lens = torch.cat(lens_succ)
    success_rate = n_succ / max(n_ep, 1)
    print(
        f"[expert] {args.checkpoint}: success {success_rate:.4f} over {n_ep} episodes;"
        f" first-success step mean {lens.mean().item() if len(lens) else float('nan'):.1f};"
        f" action components clipped by the +-{action_scale.max().item():g} bound: {n_clipped / max(n_components, 1):.5f}"
    )

    if buffer is not None:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        buffer.save(args.output)
        data = torch.load(args.output, weights_only=False, mmap=True)  # mmap: no second in-RAM copy of the buffer
        data["metadata"] = {
            "task": args.task,
            "checkpoint": os.path.abspath(args.flashsac_checkpoint or args.checkpoint),
            "policy": "flashsac plain sample" if args.flashsac_checkpoint else "rsl_rl expert",
            "n_step": fs_cfg.algorithm.n_steps,
            "gamma": fs_cfg.algorithm.gamma,
            "obs_groups": buffer._store_groups,
            "num_envs": args.num_envs,
            "num_steps": args.num_steps,
            "episodes": n_ep,
            "success_rate": success_rate,
            "action_scale": action_scale.tolist(),
            "clipped_fraction": n_clipped / max(n_components, 1),
        }
        torch.save(data, args.output + ".tmp")
        os.replace(args.output + ".tmp", args.output)
        print(f"[expert] wrote {data['num_in_buffer']} transitions to {args.output}")
    env.close()


if __name__ == "__main__":
    main()
    app.close()
