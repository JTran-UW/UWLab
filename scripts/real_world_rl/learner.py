# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Real-world RL learner: rsl_rl_flashsac OffPolicyRunner + FlashSACRGB trained from labeled episodes in a file queue.

Episodes (actor) + labels (labeler) are ingested in order through FlashSACRGB.process_env_step, exactly as training
stores env steps; after each episode the learner runs updates until updates == utd x transitions, publishes the live
actor as a stochastic TorchScript policy (version = episodes ingested) and periodically saves a runner checkpoint.
See protocol.py for the file layout.

    python learner.py --root <queue dir> --agent_yaml <run>/params/agent.yaml --init_checkpoint <model.pt> \
        --recipe recipe_1env.yaml --total_updates 160000 --log_dir <dir>
"""

from __future__ import annotations

import argparse
import copy
import glob
import os
import signal
import sys
import time

import torch
import yaml
from tensordict import TensorDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol  # noqa: E402

from rsl_rl_flashsac.runners import OffPolicyRunner  # noqa: E402
from uwlab_rl.flashsac.export import build_stochastic_policy  # noqa: E402

RESET_LOAD_CFG = {"actor": True, "critic": True, "optimizer": False, "iteration": False}
SHUTDOWN = {"signal": None}  # set by SIGTERM / SIGINT: finish the current episode, save, exit 0


def request_shutdown(signum, frame) -> None:
    if SHUTDOWN["signal"] is None:
        print(f"[learner] signal {signum}: finishing the current episode, then saving and exiting", flush=True)
    SHUTDOWN["signal"] = signum


class QueueEnv:
    """Stand-in VecEnv for OffPolicyRunner construction (obs shapes, action scaling); never stepped."""

    def __init__(self, groups: dict, action_scale, device: str):
        self.num_envs, self.device, self.cfg = 1, device, {}
        self.action_scale = torch.tensor(action_scale, dtype=torch.float32)
        self.action_bias = torch.zeros_like(self.action_scale)
        self.num_actions = self.action_scale.numel()
        self._obs = TensorDict({k: torch.zeros(1, *shape) for k, shape in groups.items()}, batch_size=[1])

    def get_observations(self) -> TensorDict:
        return self._obs.to(self.device)


def set_dotted(cfg: dict, key: str, value) -> None:
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node[p]
    node[parts[-1]] = value  # new leaf keys allowed (e.g. options newer than the pretraining agent.yaml)


class Learner:
    def __init__(self, root: str, agent_cfg: dict, log_dir: str | None, device: str = "cuda:0", utd: float = 1.0,
                 image_shape=(6, 64, 64), state_dim: int = 19, episode_length: int = 160):
        cfg = copy.deepcopy(agent_cfg)
        alg = cfg["algorithm"]
        assert alg.get("learning_rate_decay_steps"), "set algorithm.learning_rate_decay_steps (= planned total updates)"
        alg["num_learning_epochs"], alg["num_mini_batches"] = 1, 1
        cfg["num_steps_per_env"] = episode_length
        cfg.setdefault("extras_episode_window", 10)
        self.root, self.device, self.utd, self.log_dir = root, device, utd, log_dir
        self.img_g, self.st_g = alg.get("image_group", "image"), alg.get("state_group", "state")
        self.env = QueueEnv({self.img_g: tuple(image_shape), self.st_g: (state_dim,)}, cfg["action_bound_scale"], device)
        self.runner = OffPolicyRunner(self.env, cfg, log_dir=log_dir, device=device)
        self.alg = self.runner.alg
        self.n_episodes = self.n_transitions = 0
        self._example = (torch.zeros(1, *image_shape, dtype=torch.uint8), torch.zeros(1, state_dim))

    # -- state ------------------------------------------------------------------------------------------------------
    def load_init(self, path: str) -> None:
        """Start a finetune: all weights from ``path``; fresh optimizers, LR schedules, update and iteration counters."""
        self.runner.load(path, load_cfg=RESET_LOAD_CFG, map_location=self.device)
        assert self.alg.update_step == 0

    def save(self) -> str:
        self.runner.current_learning_iteration = self.n_episodes
        os.makedirs(self.log_dir, exist_ok=True)
        path = os.path.join(self.log_dir, f"model_{self.n_episodes}.pt")
        rng = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
        self.runner.save(path, infos={"episodes": self.n_episodes, "transitions": self.n_transitions, "rng": rng})
        return path

    def resume(self, path: str) -> None:
        """Reload a learner checkpoint (full training state), rebuild the replay buffer from the episode queue and
        restore the RNG state, so training continues as if uninterrupted."""
        infos = self.runner.load(path, map_location=self.device)
        for idx in range(infos["episodes"]):
            self.ingest(idx, log=False)
        assert self.n_transitions == infos["transitions"], f"re-ingested {self.n_transitions} != {infos['transitions']}"
        torch.set_rng_state(infos["rng"]["cpu"].cpu())  # runner.load's map_location moves it
        if infos["rng"]["cuda"]:
            torch.cuda.set_rng_state_all([s.cpu() for s in infos["rng"]["cuda"]])

    # -- data -------------------------------------------------------------------------------------------------------
    def _obs(self, ep: dict, t: int) -> TensorDict:
        return TensorDict({self.img_g: torch.from_numpy(ep["image"][t : t + 1]).float(),
                           self.st_g: torch.from_numpy(ep["state"][t : t + 1]).float()}, batch_size=[1]).to(self.device)

    def ingest(self, idx: int, log: bool = True) -> dict:
        """Store episode ``idx`` transition by transition via FlashSACRGB.process_env_step (as training stores env
        steps). Time-outs / aborts are truncations (bootstrapped from obs_T), safety stops terminations."""
        assert idx == self.n_episodes, f"episodes must be ingested in order: got {idx}, expected {self.n_episodes}"
        ep = protocol.read_episode(self.root, idx)
        T = ep["action"].shape[0]
        lab = protocol.read_label(self.root, idx, T)
        truncated_end = str(ep["end_reason"]) != "terminated"
        reward = torch.from_numpy(lab["reward"]).float().to(self.device)
        for t in range(T):
            self.alg._last_obs = self._obs(ep, t)
            self.alg._last_actions = torch.from_numpy(ep["action"][t : t + 1]).float().to(self.device)
            last = t == T - 1
            done = torch.tensor([float(last)], device=self.device)
            extras = {"time_outs": torch.tensor([float(last and truncated_end)], device=self.device)}
            if last and log:
                extras["log"] = {"Episode/success_once": float(lab["success"].any()),
                                 "Episode/success_steps": float(lab["success"].sum()),
                                 "Episode/length": float(T),
                                 "Episode/terminated": float(not truncated_end),
                                 "Episode/policy_lag": float(idx - int(ep["policy_version"]))}
            self.alg.process_env_step(self._obs(ep, t + 1), reward[t : t + 1], done, extras)
            if log:
                self.runner.logger.process_env_step(reward[t : t + 1], done, extras)
        self.n_episodes += 1
        self.n_transitions += T
        return {"T": T, "return": float(lab["reward"].sum()), "success": bool(lab["success"].any())}

    # -- learning ---------------------------------------------------------------------------------------------------
    def train(self) -> dict:
        """Run updates until update_step == utd x transitions ingested (none until the buffer can sample)."""
        if not self.alg.replay_buffer.can_sample():
            return {}
        owed = int(round(self.utd * self.n_transitions)) - self.alg.update_step
        sums, n = {}, 0
        for _ in range(max(owed, 0)):
            for k, v in self.alg.update().items():
                sums[k] = sums.get(k, 0.0) + v
            n += 1
        return {k: v / n for k, v in sums.items()}

    def policy(self) -> torch.jit.ScriptModule:
        return build_stochastic_policy(self.alg, *self._example, device="cpu")

    def publish(self) -> str:
        policy = self.policy()
        return protocol.publish_policy(self.root, self.n_episodes, lambda f: torch.jit.save(policy, f))

    def run(self, max_episodes: int, save_every: int, poll: float = 1.0, idle_timeout: float = 0.0) -> None:
        self.runner.logger.init_logging_writer()
        self.publish()
        start, idle_since = self.n_episodes, time.time()
        while self.n_episodes < max_episodes:
            if SHUTDOWN["signal"] is not None:
                print(f"[learner] shutdown: saving at {self.n_episodes} episodes", flush=True)
                break
            if not protocol.ready(self.root, self.n_episodes):
                stop = protocol.read_stop(self.root)
                if stop is not None and self.n_episodes >= stop:
                    print(f"[learner] actor stopped at {stop} episodes: saving and exiting", flush=True)
                    break
                if idle_timeout and time.time() - idle_since > idle_timeout:
                    print(f"[learner] idle for {idle_timeout:.0f} s, stopping at {self.n_episodes} episodes", flush=True)
                    break
                time.sleep(poll)
                continue
            t0 = time.time()
            info = self.ingest(self.n_episodes)
            t1 = time.time()
            losses = self.train()
            path = self.publish()
            t2 = time.time()
            it = self.n_episodes - 1
            self.runner.logger.log(it=it, start_it=start, total_it=max_episodes, collect_time=t1 - t0,
                                   learn_time=t2 - t1, loss_dict=losses, learning_rate=self.alg.actor_learning_rate,
                                   action_std=self.alg.get_policy().output_std, rnd_weight=None, print_minimal=True)
            if self.runner.logger.writer is not None:
                self.runner.logger.writer.add_scalar("Train/update_step", self.alg.update_step, it)
                self.runner.logger.writer.add_scalar("Train/transitions", self.n_transitions, it)
            print(f"[learner] ep {it}: T {info['T']} return {info['return']:.3f} success {info['success']} | "
                  f"updates {self.alg.update_step} | published {os.path.basename(path)} | ingest {t1 - t0:.1f} s "
                  f"train+publish {t2 - t1:.1f} s", flush=True)
            if save_every and self.n_episodes % save_every == 0:
                self.save()
            idle_since = time.time()
        self.save()
        if self.runner.logger.writer is not None:
            self.runner.logger.stop_logging_writer()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="Queue dir (episodes/, labels/, policies/).")
    p.add_argument("--agent_yaml", required=True, help="params/agent.yaml of the pretraining run.")
    p.add_argument("--init_checkpoint", help="Pretrained model_*.pt to finetune (fresh optimizers).")
    p.add_argument("--resume", help="Learner checkpoint to continue from (re-ingests the queue); 'auto' = newest "
                                    "model_*.pt in --log_dir if any, else start from --init_checkpoint.")
    p.add_argument("--recipe", help="YAML of dotted agent-cfg overrides, e.g. algorithm.mini_batch_size: 512.")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Extra dotted overrides (YAML values).")
    p.add_argument("--total_updates", type=int, required=True, help="Cosine LR horizon in updates.")
    p.add_argument("--utd", type=float, default=1.0, help="Updates per ingested transition.")
    p.add_argument("--log_dir", required=True)
    p.add_argument("--logger", default="tensorboard", help="'tensorboard' or a W&B project name.")
    p.add_argument("--max_episodes", type=int, default=100000)
    p.add_argument("--save_every", type=int, default=10, help="Checkpoint every N episodes.")
    p.add_argument("--poll", type=float, default=1.0)
    p.add_argument("--idle_timeout", type=float, default=0.0, help="Stop after this many idle seconds (0 = never).")
    p.add_argument("--episode_length", type=int, default=160)
    p.add_argument("--image_shape", default="6,64,64")
    p.add_argument("--state_dim", type=int, default=19)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--publish_only", action="store_true", help="Load, publish the stochastic policy, and exit.")
    a = p.parse_args()
    signal.signal(signal.SIGTERM, request_shutdown)
    signal.signal(signal.SIGINT, request_shutdown)
    if a.resume == "auto":
        ckpts = sorted(glob.glob(os.path.join(a.log_dir, "model_*.pt")), key=lambda q: int(q.split("_")[-1][:-3]))
        a.resume = ckpts[-1] if ckpts else None
        assert a.resume or a.init_checkpoint, "--resume auto found no checkpoint and no --init_checkpoint was given"
    elif a.resume:
        assert not a.init_checkpoint, "give one of --init_checkpoint / --resume"

    with open(a.agent_yaml) as f:
        cfg = yaml.unsafe_load(f)
    overrides = {}
    if a.recipe:
        with open(a.recipe) as f:
            overrides.update(yaml.safe_load(f) or {})
    for kv in a.set:
        k, v = kv.split("=", 1)
        overrides[k] = yaml.safe_load(v)
    overrides["algorithm.learning_rate_decay_steps"] = a.total_updates
    for k, v in overrides.items():
        set_dotted(cfg, k, v)
    cfg["logger"] = "tensorboard" if a.logger == "tensorboard" else {"class_name": "WandbLogWriter", "project_name": a.logger}
    cfg["seed"] = a.seed
    torch.manual_seed(a.seed)
    os.makedirs(a.log_dir, exist_ok=True)
    with open(os.path.join(a.log_dir, "learner_cfg.yaml"), "w") as f:
        yaml.safe_dump({"args": vars(a), "overrides": overrides}, f)

    learner = Learner(a.root, cfg, a.log_dir, device=a.device, utd=a.utd,
                      image_shape=tuple(int(x) for x in a.image_shape.split(",")), state_dim=a.state_dim,
                      episode_length=a.episode_length)
    if a.resume:
        print(f"[learner] resuming from {a.resume}", flush=True)
        learner.resume(a.resume)
    else:
        learner.load_init(a.init_checkpoint)
    print(f"[learner] start at episode {learner.n_episodes}, update_step {learner.alg.update_step}", flush=True)
    alg, ac = learner.alg, cfg["algorithm"]
    rb, eb = alg.replay_buffer, getattr(alg, "expert_buffer", None)
    em = getattr(eb, "metadata", {}) if eb is not None else {}
    print(f"[learner] effective: n_steps {alg.n_steps} gamma {alg.gamma} | batch {ac['mini_batch_size']} x "
          f"1 per update (utd {a.utd} = {a.utd * a.episode_length:g} updates per {a.episode_length}-step episode) | actor every "
          f"{alg.actor_update_period} | replay {rb._max_length} (min {rb._min_length}) on {rb._device} | expert ratio "
          f"{alg.expert_ratio} buffer {eb.size if eb is not None else 0} (n_step {em.get('n_step')}, success "
          f"{em.get('success_rate')}, {os.path.basename(str(ac.get('expert_buffer_path')))}) | lr {ac['learning_rate_peak']}->"
          f"{ac['learning_rate_end']} actor {ac.get('actor_learning_rate')} temp {ac.get('temperature_learning_rate')} | "
          f"target entropy {alg.temp_target_entropy:.3f} | aux {getattr(alg, 'aux_group', '')!r} | "
          f"policy_ema {ac.get('policy_ema')} | critic_backup {getattr(alg, 'critic_backup', 'learned')} "
          f"({getattr(alg, 'critic_backup_reduce', '-')}) | device {alg.device}", flush=True)
    if a.publish_only:
        print(f"[learner] published {learner.publish()}", flush=True)
        return
    learner.run(a.max_episodes, a.save_every, a.poll, a.idle_timeout)


if __name__ == "__main__":
    main()
