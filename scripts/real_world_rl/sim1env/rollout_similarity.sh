#!/bin/bash
# Record the run5 base policy on the combo gap (state 158, pinned physics, nominal visuals) deterministic + with training
# noise, then assemble a sequential labelled mp4. usage (SCRIPT=combo_video.sh): combo_video.sh <tag>
C=checkpoints/run5_sparse_m19999/model_19999.pt
O=runs/rollout_similarity; mkdir -p $O
E=env.events; G=$E.dynamics_gap.params; P=$E.reset_from_reset_states.params
BASE=(presets=newton_mjwarp,newton_renderer env.sim.physics.solver_cfg.njmax=400 env.scene.insertive_object=peg
      env.scene.receptive_object=peghole env.rewards.ee_asset_distance=null env.rewards.dense_success_reward=null
      agent.algorithm.encoder_num_cameras=2 agent.algorithm.encoder_width=0.55 "agent.algorithm.aux_group=''"
      agent.algorithm.policy_ema=0.0 "$P.reset_types=[ObjectAnywhereEEAnywhere]" "$P.probs=[1.0]" )
NR=($E.robot_material.params.static_friction_range=[0.75,0.75] $E.robot_material.params.dynamic_friction_range=[0.6,0.6]
    $E.insertive_object_material.params.static_friction_range=[1.5,1.5] $E.insertive_object_material.params.dynamic_friction_range=[1.4,1.4]
    $E.receptive_object_material.params.static_friction_range=[0.4,0.4] $E.receptive_object_material.params.dynamic_friction_range=[0.325,0.325]
    $E.table_material.params.static_friction_range=[0.45,0.45] $E.table_material.params.dynamic_friction_range=[0.35,0.35]
    $E.randomize_robot_mass.params.mass_distribution_params=[1.0,1.0] $E.randomize_insertive_object_mass.params.mass_distribution_params=[0.11,0.11]
    $E.randomize_receptive_object_mass.params.mass_distribution_params=[1.0,1.0] $E.randomize_table_mass.params.mass_distribution_params=[1.0,1.0]
    $E.randomize_gripper_actuator_parameters.params.stiffness_distribution_params=[1.0,1.0]
    $E.randomize_gripper_actuator_parameters.params.damping_distribution_params=[1.0,1.0]
    $E.randomize_arm_sysid.params.scale_range=[1.0,1.0] $E.randomize_arm_sysid.params.delay_range=[0,0]
    $E.randomize_osc_gains.params.scale_range=[1.0,1.0])
GOV=($G.osc_kp_xyz_scale=2.5 $G.osc_kp_rpy_scale=2.5 $G.peg_mass=2.0 $G.peg_friction=3.5 $G.socket_friction=1.2)
TASK=OmniReset-Ur5eRobotiq2f85-RelCartesianOSC-Vision-FlashSAC-WristSide-Sysid-Aux-RGB-Real2SimV4-ArmJoints-VisRand4s-v0
for gap in none combo; do
  [ -f $O/resets_$gap.npz ] && continue
  g=(); [ $gap = combo ] && g=("${GOV[@]}")
  timeout 1500 /opt/venv/bin/python -u scripts/real_world_rl/combo_video/record_internal.py --task $TASK --checkpoint $C \
    --out $O/resets_$gap.npz --num_envs 24 --stochastic --visualizer none "${BASE[@]}" "${NR[@]}" "${g[@]}" > $O/resets_$gap.log 2>&1
  echo "$(date +%H:%M) $gap exit $? $(grep '^\[rollout_rec\] 24' $O/resets_$gap.log)"
done
