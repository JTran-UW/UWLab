#!/bin/bash
# Exploration-family feasibility screen on one gap (explore_screen.py): per batch 512 envs = 8 groups x 64 (group 0 =
# unperturbed control), 2 rounds -> 128 episodes per group; loops mags x direction batches; skips finished batches.
# usage (SCRIPT=explore_screen.sh): explore_screen.sh <family> <gap: combo>
FAM=$1; GAPN=${2:-combo}
C=checkpoints/run5_sparse_m19999/model_19999.pt
O=runs/explore_screen/$GAPN; mkdir -p $O
export UWLAB_NOMINAL_VISUALS=1
E=env.events; G=$E.dynamics_gap.params; P=$E.reset_from_reset_states.params
BASE=(presets=newton_mjwarp,newton_renderer env.sim.physics.solver_cfg.njmax=400 env.scene.insertive_object=peg
      env.scene.receptive_object=peghole env.rewards.ee_asset_distance=null env.rewards.dense_success_reward=null
      agent.algorithm.encoder_num_cameras=2 agent.algorithm.encoder_width=0.55 "agent.algorithm.aux_group=''"
      agent.algorithm.policy_ema=0.0 "$P.reset_types=[ObjectAnywhereEEAnywhere]" "$P.probs=[1.0]" "$P.state_indices=[158]")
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
case $GAPN in
  combo) GOV=($G.osc_kp_xyz_scale=2.5 $G.osc_kp_rpy_scale=2.5 $G.peg_mass=2.0 $G.peg_friction=3.5 $G.socket_friction=1.2) ;;
esac
for mag in ${MAGS:-0.3 0.6}; do for ds in 0 7 14; do
  out=$O/${FAM}_m${mag}_d${ds}.json
  [ -f $out ] && continue
  timeout ${BATCH_TIMEOUT:-1500} /opt/venv/bin/python -u scripts/real_world_rl/explore_screen.py --task \
    OmniReset-Ur5eRobotiq2f85-RelCartesianOSC-Vision-FlashSAC-WristSide-Sysid-Aux-RGB-Real2SimV4-ArmJoints-VisRand4s-v0 \
    --checkpoint $C --out $out --num_envs 512 --groups 8 --rounds 2 --seed 7 --family $FAM --mag $mag --dir_start $ds \
    --calib runs/explore_screen/base_combo_replay.pt --visualizer none "${BASE[@]}" "${NR[@]}" "${GOV[@]}" \
    > $O/${FAM}_m${mag}_d${ds}.log 2>&1
  echo "$(date +%H:%M) $FAM mag $mag dirs $ds exit $? $(grep -h '^\[explore_screen\] .* group' $O/${FAM}_m${mag}_d${ds}.log | sed -E 's/.*group ([0-9]+) dir [^:]*: ([0-9.]+).*/g\1=\2/' | tr '\n' ' ')"
done; done
