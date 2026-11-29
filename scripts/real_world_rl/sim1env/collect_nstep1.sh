#!/bin/bash
# Run #5's expert buffer (Tillicum 417373, collected before the Newton friction-DR fix) re-collected with n_step=1:
# same command / seed / expert; only agent.algorithm.n_steps differs. Runs inside the container (submit_hyak.sh SCRIPT=).
set -e
export UWLAB_NEWTON_MATERIAL_UPSTREAM=1
W=/workspace/uwlab
OUT=$W/experts/omnireset_newton_symppo_ft2500_flashsac_rgbcolor_wristside_sysid_aux_real2sim_v4_armjoints_visrandperstep_sparse_nstep1.pt
[ -f "$OUT" ] && { echo "[collect] $OUT exists"; exit 0; }
exec ${RUNNER:-python -u} scripts/tools/collect_flashsac_expert_buffer.py \
  --task OmniReset-Ur5eRobotiq2f85-RelCartesianOSC-Vision-FlashSAC-WristSide-Sysid-Aux-RGB-Real2SimV4-ArmJoints-VisRandPerStep-v0 \
  --checkpoint $W/checkpoints/newton_symmetry_ppo_finetuned_model2500.pt --expert_agent rsl_rl_cfg_entry_point \
  --fs_agent flashsac_cfg_entry_point --obs_dtype image=uint8 --num_envs 1024 --num_steps 320 --buffer_device cpu \
  --enable_cameras --output "$OUT" --visualizer none presets=newton_mjwarp,newton_renderer \
  env.sim.physics.solver_cfg.njmax=400 env.scene.insertive_object=peg env.scene.receptive_object=peghole \
  env.rewards.ee_asset_distance=null env.rewards.dense_success_reward=null agent.algorithm.n_steps=1
