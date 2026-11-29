#!/bin/bash
# Add the collector's metadata to the n_step=1 expert buffer (job 42973899 died in its metadata rewrite on GPFS):
# load into RAM, write node-local, then move into place. Values from that job's log / command.
set -e
W=/workspace/uwlab
OUT=$W/experts/omnireset_newton_symppo_ft2500_flashsac_rgbcolor_wristside_sysid_aux_real2sim_v4_armjoints_visrandperstep_sparse_nstep1.pt
rm -f "$OUT.tmp"
/opt/venv/bin/python -u - "$OUT" <<'PY'
import os, shutil, sys, torch
out = sys.argv[1]
d = torch.load(out, map_location="cpu", weights_only=False)
assert "metadata" not in d, "already has metadata"
n = int(d["num_in_buffer"])
print("keys", list(d), "num_in_buffer", n, {k: tuple(v.shape) for k, v in d["observation"].items()}, flush=True)
r = d["reward"][:n]
print(f"reward min {r.min().item():.4f} max {r.max().item():.4f} mean {r.mean().item():.5f}; terminated {d['terminated'][:n].sum().item():.0f} truncated {d['truncated'][:n].sum().item():.0f}", flush=True)
d["metadata"] = {
    "task": "OmniReset-Ur5eRobotiq2f85-RelCartesianOSC-Vision-FlashSAC-WristSide-Sysid-Aux-RGB-Real2SimV4-ArmJoints-VisRandPerStep-v0",
    "checkpoint": "/workspace/uwlab/checkpoints/newton_symmetry_ppo_finetuned_model2500.pt",
    "n_step": 1, "gamma": 0.99, "obs_groups": ["aux_state", "image", "vision_state"], "num_envs": 1024, "num_steps": 320,
    "episodes": 2048, "success_rate": 2013 / 2048,
    "action_scale": [17.04, 16.88, 27.88, 16.03, 20.52, 6.46, 11.53], "clipped_fraction": 0.0123,
    "note": "collector metadata added by finalize_nstep1.sh (collect job 42973899, UWLAB_NEWTON_MATERIAL_UPSTREAM=1)",
}
local = os.path.join(os.environ.get("TMPDIR", "/tmp"), "nstep1.pt")
torch.save(d, local)
del d
os.remove(out)  # gscratch quota is shared and ~full: never hold two 16 GB copies there
shutil.copyfile(local, out + ".tmp")
os.replace(out + ".tmp", out)
os.remove(local)
chk = torch.load(out, map_location="cpu", weights_only=False, mmap=True)
print("[finalize] metadata", chk["metadata"], "num_in_buffer", chk["num_in_buffer"], flush=True)
PY
