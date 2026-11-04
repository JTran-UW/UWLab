# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Probe which physics writes reach Newton (model.*) and the MuJoCo-Warp solver (mjw_model.*) on an omnireset task.

Snapshots every warp array of the Newton model and of solver.mjw_model, then: (1) env.reset(), (2) re-applies each
physics DR event term (materials, masses, actuator gains, sysid, dynamics_gap) one at a time, (3) steps through a
visual re-randomization interval. After each, prints which arrays changed and at which shapes / bodies / dofs.

usage: run_sif31.sh scripts/real_world_rl/probe_newton_writes.py [--cameras] --task <id> <hydra overrides>
"""

import argparse
import re
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="OmniReset-Ur5eRobotiq2f85-RelCartesianOSC-Vision-FlashSAC-WristSide-Sysid-Aux-RGB-Real2SimV4-ArmJoints-VisRand4s-v0")
parser.add_argument("--agent", default="flashsac_cfg_entry_point")
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--cameras", action="store_true", help="Enable cameras (required by vision tasks).")
parser.add_argument("--interval_steps", type=int, default=45, help="Steps for the visual re-randomization check.")
parser.add_argument("--term_filter", default="material|mass|actuator|gripper|sysid|dynamics_gap|friction|armature",
                    help="Regex over event term names to re-apply.")
AppLauncher.add_app_launcher_args(parser)
if not any("--enable_cameras" in a.option_strings for a in parser._actions):
    parser.add_argument("--enable_cameras", action="store_true", default=False)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = args_cli.cameras
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import numpy as np
import torch
import warp as wp

import isaaclab_tasks  # noqa: F401
import uwlab_tasks  # noqa: F401
from isaaclab_newton.physics.newton_manager import NewtonManager
from uwlab_tasks.utils.hydra import hydra_task_config


def snap() -> dict:
    out = {}
    for prefix, obj in (("model", NewtonManager._model), ("mjw", getattr(NewtonManager._solver, "mjw_model", None))):
        if obj is None:
            continue
        for name in dir(obj):
            if name.startswith("__"):
                continue
            try:
                v = getattr(obj, name)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(v, wp.array) and v.size > 0:
                try:
                    out[f"{prefix}.{name}"] = v.numpy().copy()
                except Exception:  # noqa: BLE001
                    pass
    return out


class Labels:
    def __init__(self):
        m, s = NewtonManager._model, NewtonManager._solver
        self.m = m
        self.shape = list(m.shape_label)
        self.body = list(m.body_label)
        self.joint = list(m.joint_label)
        qd_start = m.joint_qd_start.numpy()
        self.dof = [""] * m.joint_dof_count
        for j in range(m.joint_count):
            for d in range(qd_start[j], qd_start[j + 1]):
                self.dof[d] = f"{self.joint[j]}[{d - qd_start[j]}]"
        self.geom2shape = s.mjc_geom_to_newton_shape.numpy() if hasattr(s, "mjc_geom_to_newton_shape") else None
        self.body2body = s.mjc_body_to_newton.numpy() if hasattr(s, "mjc_body_to_newton") else None
        self.dof2dof = s.mjc_dof_to_newton_dof.numpy() if hasattr(s, "mjc_dof_to_newton_dof") else None

    def name(self, key: str, idx: tuple) -> str:
        m = self.m
        if key.startswith("model."):
            n = idx[0]
            for count, labels, kind in ((m.shape_count, self.shape, "shape"), (m.body_count, self.body, "body"),
                                        (m.joint_dof_count, self.dof, "dof"), (m.joint_count, self.joint, "joint")):
                if self._len0[key] == count:
                    return f"{kind} {n} {short(labels[n])}"
            return f"[{n}]"
        # mjw arrays are (nworld, n, ...) when batched per world, else (n, ...)
        w, n = (idx[0], idx[1]) if len(idx) > 1 else (-1, idx[0])
        if "geom" in key and self.geom2shape is not None and n < self.geom2shape.shape[-1]:
            sid = self.geom2shape[max(w, 0), n] if self.geom2shape.ndim == 2 else self.geom2shape[n]
            return f"world {w} geom {n} -> shape {sid} {short(self.shape[sid]) if sid >= 0 else '(none)'}"
        def look(mp, labels_):
            if mp is None or n >= mp.shape[-1]:
                return None
            j = int(mp[max(w, 0), n] if mp.ndim == 2 else mp[n])
            return short(labels_[j]) if j >= 0 else "-"
        if "body" in key and look(self.body2body, self.body) is not None:
            return f"world {w} mjc body {n} -> {look(self.body2body, self.body)}"
        if "dof" in key and look(self.dof2dof, self.dof) is not None:
            return f"world {w} mjc dof {n} -> {look(self.dof2dof, self.dof)}"
        return f"world {w} [{n}]"


def short(label: str) -> str:
    return re.sub(r"^/World/envs/", "", label)


def diff(a: dict, b: dict, labels: Labels, title: str, max_items: int = 8) -> list[str]:
    changed = []
    for k in sorted(b):
        if k not in a or a[k].shape != b[k].shape:
            continue
        x, y = a[k], b[k]
        if x.dtype.kind == "f":
            mask = ~np.isclose(x, y, rtol=0, atol=0, equal_nan=True)
        else:
            mask = x != y
        per_world = k.startswith("mjw.") and mask.ndim >= 2 and mask.shape[0] == labels.nworld
        if per_world:
            mask = mask.reshape(mask.shape[0], mask.shape[1], -1).any(axis=2) if mask.ndim > 2 else mask
        elif mask.ndim > 1:
            mask = mask.reshape(mask.shape[0], -1).any(axis=1)
        idx = np.argwhere(mask)
        if len(idx):
            changed.append(k)
            names = [labels.name(k, tuple(int(v) for v in i)) for i in idx[:max_items]]
            print(f"    {k}: {len(idx)} changed  e.g. " + " | ".join(names), flush=True)
    if not changed:
        print("    (nothing changed in model.* or mjw.*)", flush=True)
    return changed


def collider_report(labels: Labels, tag: str) -> None:
    """Friction the physics actually uses for env_0 colliders: model.shape_material_mu and mjw geom_friction."""
    from newton import ShapeFlags

    m = NewtonManager._model
    mu = m.shape_material_mu.numpy()
    flags = m.shape_flags.numpy()
    mjw = NewtonManager._solver.mjw_model
    gf = mjw.geom_friction.numpy()
    g2s = labels.geom2shape
    shape2geom = {}
    if g2s is not None:
        g = g2s[0] if g2s.ndim == 2 else g2s
        shape2geom = {int(s): gi for gi, s in enumerate(g) if s >= 0}
    print(f"  [{tag}] env_0 colliders: model mu | mjw geom_friction[0] (world 0)", flush=True)
    for i, label in enumerate(labels.shape):
        if "/env_0/" not in label or not (int(flags[i]) & int(ShapeFlags.COLLIDE_SHAPES)):
            continue
        gi = shape2geom.get(i)
        g = f"{(gf[0, gi, 0] if gf.ndim == 3 else gf[gi, 0]):.3f}" if gi is not None else "no geom"
        print(f"    shape {i:4d} mu {mu[i]:.3f} | geom {g:>7s}  {short(label)}", flush=True)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env = gym.make(args_cli.task, cfg=env_cfg)
    base = env.unwrapped
    m = NewtonManager._model
    from newton import ShapeFlags

    flags = m.shape_flags.numpy()
    n_col = int(sum(1 for f in flags if int(f) & int(ShapeFlags.COLLIDE_SHAPES)))
    print(f"[probe] task {args_cli.task} cameras={args_cli.cameras} envs={base.num_envs}: {m.shape_count} shapes "
          f"({n_col} colliding, {m.shape_count - n_col} non-colliding), {m.body_count} bodies, {m.joint_dof_count} dofs; "
          f"solver {type(NewtonManager._solver).__name__}", flush=True)
    labels = Labels()
    labels._len0 = {}
    labels.nworld = base.num_envs
    zero = torch.zeros(base.num_envs, base.action_manager.total_action_dim, device=base.device)

    def snap_l():
        s = snap()
        for k, v in s.items():
            labels._len0.setdefault(k, v.shape[0])
        return s

    s0 = snap_l()
    collider_report(labels, "after construction (startup events)")
    env.reset()
    env.step(zero)
    s1 = snap_l()
    print("[probe] reset + 1 step:", flush=True)
    diff(s0, s1, labels, "reset")

    em = base.event_manager
    ids = torch.arange(base.num_envs, device=base.device)
    pat = re.compile(args_cli.term_filter)
    for mode in ("startup", "reset"):
        for name, cfg in zip(em._mode_term_names.get(mode, []), em._mode_term_cfgs.get(mode, [])):
            if not pat.search(name):
                continue
            a = snap_l()
            cfg.func(base, ids, **cfg.params)
            env.step(zero)  # lets queued model changes reach the solver
            b = snap_l()
            print(f"[probe] re-applied {mode} term '{name}' ({getattr(cfg.func, '__name__', type(cfg.func).__name__)}):", flush=True)
            diff(a, b, labels, name)

    a = snap_l()
    for _ in range(args_cli.interval_steps):
        env.step(zero)
    b = snap_l()
    print(f"[probe] {args_cli.interval_steps} more steps (visual re-randomization interval, episode resets):", flush=True)
    diff(a, b, labels, "interval")
    collider_report(labels, "end")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
