#!/bin/bash
# End-to-end sim smoke test of the real-world-rl finetune recipe (1 env, ArmJoints task, model_19999, real expert buffer).
# usage: bash real_world_rl_sim_smoke.sh <run_name> [extra hydra overrides...]
set -uo pipefail
W=$(cd "$(dirname "$0")/../../.." && pwd)
RUN=$1; shift
cd "$W" && bash run_sif31.sh scripts/reinforcement_learning/flashsac/train.py \
  --task OmniReset-Ur5eRobotiq2f85-RelCartesianOSC-Vision-FlashSAC-WristSide-Sysid-Aux-RGB-Real2SimV4-ArmJoints-v0 \
  --num_envs 1 --seed 1 --enable_cameras --logger tensorboard --max_iterations 3 --run_name "$RUN" \
  --resume_path "$W/checkpoints/armjoints_m19999/model_19999.pt" --reset_optimizers --visualizer none \
  presets=newton_mjwarp,newton_renderer env.sim.physics.solver_cfg.njmax=400 env.scene.insertive_object=peg \
  env.scene.receptive_object=peghole "env.events.reset_from_reset_states.params.probs=[1,1,1,1]" \
  agent.num_steps_per_env=160 agent.save_interval=1 agent.algorithm.num_mini_batches=160 \
  agent.algorithm.mini_batch_size=512 agent.algorithm.buffer_min_length=100 agent.algorithm.replay_buffer_size=200000 \
  agent.algorithm.expert_buffer_path="$W/experts/omnireset_newton_symppo_ft2500_flashsac_rgbcolor_wristside_sysid_aux_real2sim_v4_armjoints.pt" \
  agent.algorithm.expert_ratio=0.75 agent.algorithm.expert_buffer_device=cpu agent.algorithm.learning_rate_init=3e-5 agent.algorithm.learning_rate_peak=3e-5 \
  agent.algorithm.learning_rate_end=1.5e-5 agent.algorithm.actor_learning_rate=5e-6 \
  agent.algorithm.temperature_learning_rate=3e-5 agent.algorithm.aux_head=mlp agent.algorithm.aux_weight=0.1 \
  agent.algorithm.policy_ema=0.0 agent.algorithm.encoder_num_cameras=2 agent.algorithm.encoder_width=0.55 "$@"
