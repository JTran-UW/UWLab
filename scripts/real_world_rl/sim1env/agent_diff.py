"""Hydra overrides that turn the task's registered FlashSAC agent cfg into a run's params/agent.yaml (exact parity).

    python agent_diff.py <params/agent.yaml> [--entry module:Class]  -> prints one 'agent.<key>=<value>' per line
"""
import argparse, importlib, sys
import yaml

p = argparse.ArgumentParser()
p.add_argument("agent_yaml")
p.add_argument("--entry", default="uwlab_tasks.manager_based.manipulation.omnireset.config.ur5e_robotiq_2f85.agents."
                                  "flashsac_cfg:OmniReset_FlashSACRGB4096SysidAuxRunnerCfg")
a = p.parse_args()
mod, cls = a.entry.split(":")
default = getattr(importlib.import_module(mod), cls)().to_dict()
target = yaml.unsafe_load(open(a.agent_yaml))


def norm(v):
    return list(v) if isinstance(v, tuple) else v


def walk(d, t, prefix):
    for k in sorted(set(d) | set(t)):
        key = f"{prefix}{k}"
        if k not in t:
            print(f"# only in default: {key}={d[k]!r}", file=sys.stderr); continue
        if k not in d:
            print(f"# only in target (not overridable): {key}={t[k]!r}", file=sys.stderr); continue
        dv, tv = d[k], t[k]
        if isinstance(dv, dict) and isinstance(tv, dict):
            walk(dv, tv, key + "."); continue
        if norm(dv) != norm(tv):
            print(f"# {key}: default {dv!r} -> run {tv!r}", file=sys.stderr)
            print(f"agent.{key}={yaml.safe_dump(norm(tv), default_flow_style=True).strip().removesuffix('...').strip()}")


walk(default, target, "")
