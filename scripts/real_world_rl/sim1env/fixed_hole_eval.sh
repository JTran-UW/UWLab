#!/bin/bash
# Deterministic success (mean action) of a finetuned run vs the base policy under the friction gap: narrow (state 158) and
# wide (all ObjectAnywhereEEAnywhere states) resets, pinned physics, nominal visuals. 128 envs x 8 rounds = 1024 episodes.
# usage (via submit_hyak.sh SCRIPT=wide_eval.sh): wide_eval.sh <out_dir> <tag> <checkpoint>...
OUT=runs/wide_eval; mkdir -p $OUT
E=env.events; G=$E.dynamics_gap.params; P=$E.reset_from_reset_states.params
BASE=(presets=newton_mjwarp,newton_renderer env.sim.physics.solver_cfg.njmax=400 env.scene.insertive_object=peg
      env.scene.receptive_object=peghole env.rewards.ee_asset_distance=null env.rewards.dense_success_reward=null
      agent.algorithm.encoder_num_cameras=2 agent.algorithm.encoder_width=0.55 "agent.algorithm.aux_group=''"
      agent.algorithm.policy_ema=0.0 agent.algorithm.actor_encoder=frozen "$P.reset_types=[ObjectAnywhereEEAnywhere]" "$P.probs=[1.0]")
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
FRIC=($G.peg_friction=3.5 $G.socket_friction=1.2 $G.osc_kp_xyz_scale=1.0 $G.osc_kp_rpy_scale=1.0)
TASK=OmniReset-Ur5eRobotiq2f85-RelCartesianOSC-Vision-FlashSAC-WristSide-Sysid-Aux-RGB-Real2SimV4-ArmJoints-VisRand4s-v0
ev() { tag=$1; ck=$2; shift 2; [ -f $OUT/$tag.json ] && return
  ${RUNNER_PY:-/opt/venv/bin/python -u} scripts/reinforcement_learning/flashsac/eval_success.py --task $TASK --checkpoint $ck --out $OUT/$tag.json \
    --num_envs ${NE:-128} --rounds ${NR_:-8} --seed 7 --noise mean --per_state --visualizer none "${BASE[@]}" "${NR[@]}" "$@" > $OUT/$tag.log 2>&1
  echo "[wide] $tag exit $? $(grep "overall" $OUT/$tag.log)"; }
# usage: fixed_hole_eval.sh <tag>=<ckpt>=<gap none|fric> ...   FIXED=1 uses the fixed-hole reset dataset
shift 0
[ "${FIXED:-1}" = 1 ] && BASE+=("$P.dataset_dir=datasets/OmniReset_fixedhole")
for kv in "$@"; do IFS== read t c g <<< "$kv"; if [ "$g" = fric ]; then ev ${t}_fric_fixedhole $c "${FRIC[@]}"; else ev ${t}_nogap_fixedhole $c; fi; done
