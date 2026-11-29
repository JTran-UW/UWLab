# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""File protocol between the real-world RL actor, labeler and learner (numpy only; Python 3.9+).

<root>/episodes/ep_000123.npz   actor:   image uint8 (T+1, C, H, W), state float32 (T+1, S) = obs_0..obs_T,
                                         action float32 (T, A) in [-1, 1] (replay-buffer action), end_reason, policy_version
<root>/labels/ep_000123.npz     labeler: reward float32 (T,), success uint8 (T,)
<root>/policies/policy_000124.pt learner: TorchScript StochasticPolicy trained on episodes < 124; latest.json points to it
<root>/STOP.json                actor:   {"episodes": N} when the operator quits: learner / labeler finish episodes < N, exit
<root>/discarded.jsonl          actor:   one line per episode the operator threw away (never written to episodes/)
Every file is written to a temporary name and renamed, so readers never see partial files.
"""

from __future__ import annotations

import json
import os

import numpy as np

END_REASONS = ("timeout", "terminated", "aborted")
"""timeout: hit max steps (truncation, bootstrapped); terminated: safety stop (no bootstrap); aborted: operator stop
(truncation, bootstrapped from the last obs)."""


def episode_path(root: str, idx: int) -> str:
    return os.path.join(root, "episodes", f"ep_{idx:06d}.npz")


def label_path(root: str, idx: int) -> str:
    return os.path.join(root, "labels", f"ep_{idx:06d}.npz")


def policy_path(root: str, version: int) -> str:
    return os.path.join(root, "policies", f"policy_{version:06d}.pt")


def _atomic(path: str, write) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_savez(path: str, **arrays) -> None:
    _atomic(path, lambda f: np.savez(f, **arrays))


def check_episode(ep: dict) -> int:
    """Validate an episode dict; returns its length T."""
    image, state, action = ep["image"], ep["state"], ep["action"]
    T = action.shape[0]
    assert T >= 1, "empty episode"
    assert image.dtype == np.uint8 and image.ndim == 4 and image.shape[0] == T + 1, f"image {image.dtype} {image.shape}"
    assert state.ndim == 2 and state.shape[0] == T + 1, f"state {state.shape} for T={T}"
    assert action.ndim == 2 and np.all(np.abs(action) <= 1.0 + 1e-6), "action must be the normalized [-1, 1] action"
    assert str(ep["end_reason"]) in END_REASONS, f"end_reason {ep['end_reason']!r}"
    return T


def write_episode(root: str, idx: int, image, state, action, end_reason: str, policy_version: int, **extra) -> str:
    ep = dict(image=np.asarray(image, dtype=np.uint8), state=np.asarray(state, dtype=np.float32),
              action=np.asarray(action, dtype=np.float32), end_reason=np.array(end_reason),
              policy_version=np.array(int(policy_version)), **extra)
    check_episode(ep)
    path = episode_path(root, idx)
    atomic_savez(path, **ep)
    return path


def read_episode(root: str, idx: int) -> dict:
    with np.load(episode_path(root, idx), allow_pickle=False) as z:
        ep = {k: z[k] for k in z.files}
    check_episode(ep)
    return ep


def write_label(root: str, idx: int, reward, success, **extra) -> str:
    path = label_path(root, idx)
    atomic_savez(path, reward=np.asarray(reward, dtype=np.float32), success=np.asarray(success, dtype=np.uint8), **extra)
    return path


def read_label(root: str, idx: int, T: int) -> dict:
    with np.load(label_path(root, idx), allow_pickle=False) as z:
        lab = {k: z[k] for k in z.files}
    assert lab["reward"].shape == (T,) and lab["success"].shape == (T,), f"label shapes {lab['reward'].shape} for T={T}"
    return lab


def ready(root: str, idx: int) -> bool:
    return os.path.exists(episode_path(root, idx)) and os.path.exists(label_path(root, idx))


def publish_policy(root: str, version: int, save) -> str:
    """``save(file)`` writes the policy; then latest.json is pointed at it."""
    path = policy_path(root, version)
    _atomic(path, save)
    meta = json.dumps({"version": int(version), "path": os.path.basename(path)}).encode()
    _atomic(os.path.join(root, "policies", "latest.json"), lambda f: f.write(meta))
    return path


def latest_policy(root: str):
    """(version, path) of the newest published policy, or None."""
    p = os.path.join(root, "policies", "latest.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        meta = json.load(f)
    return int(meta["version"]), os.path.join(root, "policies", meta["path"])


def stop_path(root: str) -> str:
    return os.path.join(root, "STOP.json")


def write_stop(root: str, n_episodes: int) -> None:
    meta = json.dumps({"episodes": int(n_episodes)}).encode()
    _atomic(stop_path(root), lambda f: f.write(meta))


def read_stop(root: str):
    """Episode count the actor stopped at, or None while it is running."""
    if not os.path.exists(stop_path(root)):
        return None
    with open(stop_path(root)) as f:
        return int(json.load(f)["episodes"])


def log_discard(root: str, record: dict) -> None:
    with open(os.path.join(root, "discarded.jsonl"), "a") as f:
        f.write(json.dumps(record) + "\n")
