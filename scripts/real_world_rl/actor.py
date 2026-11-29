# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Real-world RL actor: runs episodes with the newest published stochastic policy on any RLEnv backend (sim / real)
and writes them to the queue (protocol.py). numpy + torch only (Python 3.9+); the backend imports its own stack.

    python actor.py --config <exp>.yaml
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol  # noqa: E402
from envs.base import RLEnv, make_env  # noqa: E402


def next_episode_index(root: str) -> int:
    """First index without an episode file (episodes are written in order; restarts continue here)."""
    idx = 0
    while os.path.exists(protocol.episode_path(root, idx)):
        idx += 1
    return idx


def wait_for_policy(root: str, min_version: int, poll: float, timeout: float = 0.0, tick=None):
    """Block until a policy with version >= min_version is published; returns (version, path). tick(seconds waited)
    runs every poll (e.g. to keep a live view responsive)."""
    t0 = time.time()
    while True:
        latest = protocol.latest_policy(root)
        if latest is not None and latest[0] >= min_version:
            return latest
        if timeout and time.time() - t0 > timeout:
            raise TimeoutError(f"no policy >= v{min_version} after {timeout:.0f} s (latest {latest})")
        if tick is not None:
            tick(time.time() - t0)
        time.sleep(poll)


def run_episode(env: RLEnv, policy) -> dict:
    """One episode with ``policy.act`` (FlashSAC exploration); returns the protocol arrays + recorded info."""
    return run_steps(env, policy, env.reset())


def run_steps(env: RLEnv, policy, obs: dict) -> dict:
    images, states, actions, means, infos = [obs["image"]], [obs["state"]], [], [], []
    res = None
    with torch.no_grad():
        for _ in range(env.max_steps):
            image, state = torch.from_numpy(obs["image"])[None], torch.from_numpy(obs["state"])[None]
            action, _ = policy.act(image, state)
            mean, _ = policy.mean_and_std(image, state)
            res = env.step(action[0].numpy())
            actions.append(action[0].numpy())
            means.append(mean[0].numpy())
            infos.append(res.info)
            obs = res.obs
            images.append(obs["image"])
            states.append(obs["state"])
            if res.done:
                break
    end_reason = res.end_reason if res.done else "timeout"
    extra = {f"info_{k}": np.stack([np.asarray(i[k]) for i in infos]) for k in infos[0]}
    extra.update({f"ep_{k}": np.asarray(v) for k, v in env.episode_info().items()})
    return dict(image=np.stack(images), state=np.stack(states), action=np.stack(actions).astype(np.float32),
                end_reason=end_reason, policy_mean=np.stack(means).astype(np.float32), **extra)


def run_actor(env: RLEnv, root: str, max_episodes: int, max_lag: int = 0, poll: float = 0.5,
              policy_timeout: float = 0.0, log=print) -> int:
    """Episodes until ``max_episodes`` exist in ``root``. Episode i waits for a policy trained on at least
    i - max_lag episodes (version >= i - max_lag) and records the version it used."""
    if getattr(env, "operator_review", False):
        return run_actor_reviewed(env, root, max_episodes, max_lag, poll, policy_timeout, log)
    idx = next_episode_index(root)
    version, policy = None, None
    while idx < max_episodes:
        v, path = wait_for_policy(root, idx - max_lag, poll, policy_timeout)
        if v != version:
            policy, version = torch.jit.load(path).eval(), v
        t0 = time.time()
        ep = run_episode(env, policy)
        extra = {k: v_ for k, v_ in ep.items() if k not in ("image", "state", "action", "end_reason")}
        protocol.write_episode(root, idx, ep["image"], ep["state"], ep["action"], ep["end_reason"], version, **extra)
        T = ep["action"].shape[0]
        succ = f" success {bool(ep['info_oracle_success'].any())}" if "info_oracle_success" in ep else ""
        log(f"[actor] ep {idx}: T {T} {ep['end_reason']} policy v{version} (lag {idx - version}){succ} "
            f"{time.time() - t0:.1f} s")
        idx += 1
    return idx


def _discard(root: str, ep: dict, idx: int, version: int, log) -> None:
    info = {k[3:]: ep[k].tolist() for k in ep if k.startswith("ep_")}
    protocol.log_discard(root, {"after_kept_episodes": idx, "policy_version": version, "time": time.time(),
                                "during_episode": bool(ep.get("discarded_in_episode")), **info})
    log(f"[actor] episode discarded by the operator (kept so far {idx}): {ep['end_reason']} {ep['action'].shape[0]} steps")


def run_actor_reviewed(env: RLEnv, root: str, max_episodes: int, max_lag: int = 0, poll: float = 0.5,
                       policy_timeout: float = 0.0, log=print) -> int:
    """Operator-reviewed episodes (real robot): each finished episode is held until the next reset prompt, where the
    operator keeps it (c starts the next episode, q quits) or discards it (r; logged to discarded.jsonl, never written).
    r during an episode stops and discards it at once.
    Kept episodes are written, then the next one waits for the learner. On quit, STOP.json tells the learner and
    labeler how many episodes there are."""
    idx = next_episode_index(root)
    version, policy, pending = None, None, None
    status = ""
    while True:
        quit_now = bool(getattr(env, "_quit", False))
        prefix = status + ("QUIT requested (episode aborted)\n" if quit_now and pending else "")
        decision = env.await_operator(pending=pending is not None, can_start=idx < max_episodes and not quit_now,
                                      status=prefix)
        if pending is not None:
            ep, v, t0 = pending
            if decision["discard"]:
                _discard(root, ep, idx, v, log)
                status = "last episode discarded\n"
            else:
                extra = {k: v_ for k, v_ in ep.items() if k not in ("image", "state", "action", "end_reason")}
                protocol.write_episode(root, idx, ep["image"], ep["state"], ep["action"], ep["end_reason"], v, **extra)
                log(f"[actor] ep {idx}: T {ep['action'].shape[0]} {ep['end_reason']} policy v{v} (lag {idx - v}) kept, "
                    f"{time.time() - t0:.1f} s")
                status = f"episode {idx} kept\n"
                idx += 1
            pending = None
        if decision["quit"] or quit_now or idx >= max_episodes:
            break
        need = idx - max_lag

        def tick(dt, need=need):
            what = f"LEARNER TRAINING on episode {need - 1} -> policy v{need}" if need > 0 else "waiting for policy v0"
            env.show_status(f"{status}{what}: {dt:.0f} s\n(keys ignored; the next episode starts when it is published)")

        v, path = wait_for_policy(root, need, poll, policy_timeout, tick=tick)
        if v != version:
            policy, version = torch.jit.load(path).eval(), v
        t0 = time.time()
        ep = run_steps(env, policy, env.start_episode())
        pending = (ep, version, t0)
        if getattr(env, "discard_requested", False):
            ep["discarded_in_episode"] = True
            _discard(root, ep, idx, version, log)
            pending, status = None, f"episode DISCARDED (r at step {ep['action'].shape[0]})\n"
            continue
        n_lab = int(np.sum(ep["info_operator_success"])) if "info_operator_success" in ep else 0
        status = f"episode ended: {ep['end_reason']}, {ep['action'].shape[0]} steps, {n_lab} success-labeled\n"
    protocol.write_stop(root, idx)
    log(f"[actor] stopped with {idx} kept episodes")
    return idx


def main() -> None:
    import yaml

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    a = p.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    ac = cfg["actor"]
    torch.manual_seed(ac.get("seed", 0))
    torch.set_num_threads(ac.get("torch_threads", 4))
    env = make_env(ac["env"])
    try:
        run_actor(env, cfg["root"], ac["max_episodes"], ac.get("max_lag", 0), ac.get("poll", 0.5),
                  ac.get("policy_timeout", 0.0), log=lambda s: print(s, flush=True))
    finally:
        env.close()


if __name__ == "__main__":
    main()
