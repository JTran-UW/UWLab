# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collapse an omnireset vision env cfg's visual randomization to its nominal real2sim look (no Isaac imports)."""

from __future__ import annotations

CAMS = ("side_camera", "wrist_camera")


def nominal_visuals(env_cfg) -> list[str]:
    """Collapse every visual randomization to its nominal value; returns what changed."""
    log = []
    for name in list(vars(env_cfg.events)):
        term = getattr(env_cfg.events, name)
        if term is not None and ("camera" in name or (name.endswith("_interval") and name != "dynamics_gap")):
            setattr(env_cfg.events, name, None)
            log.append(f"{name}=None")
    term = getattr(env_cfg.events, "matched_appearance", None)
    if term is not None:
        pinned = {"color_delta": 0.0, "material_delta": 0.0, "texture_probability": 0.0, "light_position_delta": 0.0,
                  "light_strength_range": (1.0, 1.0), "exposure_range": (0.0, 0.0), "white_balance_delta": 0.0,
                  "gamma_range": (1.0, 1.0), "read_noise_range": (0.0, 0.0), "shot_noise_range": (0.0, 0.0),
                  "ibl_strength_range": (0.825, 0.825), "light_tint_delta": 0.0}
        if term.params.get("key_light_half_extent") is not None:
            pinned["key_light_half_extent"] = (0.0, 0.0, 0.0)
        if term.params.get("fill_light_cone_deg") is not None:
            pinned["fill_light_cone_deg"] = 0.0
        for k, v in pinned.items():
            log.append(f"matched_appearance.{k}: {term.params.get(k, '(default)')} -> {v}")
            term.params[k] = v
        for k, v in list(term.params.items()):
            if k in pinned:
                continue
            if k == "groups":
                continue
            if k == "random_colors":
                new = {}
            elif "noise" in k and isinstance(v, (tuple, list)):
                new = (0.0, 0.0)
            elif isinstance(v, (int, float)) and not isinstance(v, bool) and (k.endswith("_delta") or k.endswith("probability")):
                new = 0.0
            elif isinstance(v, (tuple, list)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
                new = ((v[0] + v[1]) / 2,) * 2
            elif isinstance(v, dict) and all(isinstance(x, (tuple, list)) and len(x) == 2 for x in v.values()):
                new = {c: ((x[0] + x[1]) / 2,) * 2 for c, x in v.items()}
            else:
                continue
            if new != v:
                term.params[k] = new
                log.append(f"matched_appearance.{k}: {v} -> {new}")
    for name in CAMS:
        rc = getattr(getattr(env_cfg.scene, name), "renderer_cfg", None)
        if rc is not None and getattr(rc, "exposure_range", None) not in (None, (0.0, 0.0)):
            log.append(f"{name}.renderer_cfg.exposure_range: {rc.exposure_range} -> (0, 0)")
            rc.exposure_range = (0.0, 0.0)
    return log


def apply_visual_gap(env_cfg, spec: str) -> list[str]:
    """Override matched_appearance params after nominal_visuals, from a JSON dict (UWLAB_VISUAL_GAP)."""
    import json

    term = getattr(env_cfg.events, "matched_appearance", None)
    assert term is not None, "visual gap needs a matched_appearance event term"
    log = []
    if spec.startswith("@"):
        spec = open(spec[1:]).read()
    for k, v in json.loads(spec).items():
        if isinstance(v, list):
            v = tuple(v)
        if isinstance(v, dict):
            v = {kk: tuple(vv) if isinstance(vv, list) else vv for kk, vv in v.items()}
        log.append(f"matched_appearance.{k}: {term.params.get(k)} -> {v}")
        term.params[k] = v
    return log
