#!/bin/bash
# Gap difficulty screen: run5 start policy, deterministic (mean) actions, physics pinned at training midpoints, nominal
# visuals, state 158, 128 episodes per gap (eval_success.py). Skips finished gaps. usage (SCRIPT=gap_screen.sh):
# gap_screen.sh <tag> <gap names...>
TAG=$1; shift
C=checkpoints/run5_sparse_m19999/model_19999.pt
O=runs/gap_screen; mkdir -p $O
export UWLAB_NOMINAL_VISUALS=1
E=env.events; G=$E.dynamics_gap.params
NR=($E.robot_material.params.static_friction_range=[0.75,0.75] $E.robot_material.params.dynamic_friction_range=[0.6,0.6]
    $E.insertive_object_material.params.static_friction_range=[1.5,1.5] $E.insertive_object_material.params.dynamic_friction_range=[1.4,1.4]
    $E.receptive_object_material.params.static_friction_range=[0.4,0.4] $E.receptive_object_material.params.dynamic_friction_range=[0.325,0.325]
    $E.table_material.params.static_friction_range=[0.45,0.45] $E.table_material.params.dynamic_friction_range=[0.35,0.35]
    $E.randomize_robot_mass.params.mass_distribution_params=[1.0,1.0] $E.randomize_insertive_object_mass.params.mass_distribution_params=[0.11,0.11]
    $E.randomize_receptive_object_mass.params.mass_distribution_params=[1.0,1.0] $E.randomize_table_mass.params.mass_distribution_params=[1.0,1.0]
    $E.randomize_gripper_actuator_parameters.params.stiffness_distribution_params=[1.0,1.0]
    $E.randomize_gripper_actuator_parameters.params.damping_distribution_params=[1.0,1.0]
    $E.randomize_arm_sysid.params.scale_range=[1.0,1.0] $E.randomize_osc_gains.params.scale_range=[1.0,1.0])
gap() {
  case $1 in
    none) echo "" ;;
    kp25) echo "$G.osc_kp_xyz_scale=2.5 $G.osc_kp_rpy_scale=2.5" ;;
    fric) echo "$G.peg_friction=3.5 $G.socket_friction=1.2" ;;
    mass) echo "$G.peg_mass=2.0" ;;
    kp4) echo "$G.osc_kp_xyz_scale=4.0 $G.osc_kp_rpy_scale=4.0" ;;
    kp6) echo "$G.osc_kp_xyz_scale=6.0 $G.osc_kp_rpy_scale=6.0" ;;
    kp04) echo "$G.osc_kp_xyz_scale=0.4 $G.osc_kp_rpy_scale=0.4" ;;
    kp025) echo "$G.osc_kp_xyz_scale=0.25 $G.osc_kp_rpy_scale=0.25" ;;
    damp03) echo "$G.osc_damping_ratio_xyz_scale=0.3 $G.osc_damping_ratio_rpy_scale=0.3" ;;
    grip03) echo "$G.gripper_stiffness_scale=0.3" ;;
    grip01) echo "$G.gripper_stiffness_scale=0.1" ;;
    lat3) echo "LAT3" ;;
    lat5) echo "LAT5" ;;
    mass3) echo "$G.peg_mass=3.0" ;;
    mass4) echo "$G.peg_mass=4.0" ;;
    slip) echo "$G.peg_friction=0.2 $G.socket_friction=0.2" ;;
    fric5) echo "$G.peg_friction=5.0 $G.socket_friction=2.0" ;;
    combo) echo "$G.osc_kp_xyz_scale=2.5 $G.osc_kp_rpy_scale=2.5 $G.peg_mass=2.0 $G.peg_friction=3.5 $G.socket_friction=1.2" ;;
  esac
}
for g in "$@"; do
  ov=$(gap $g); delay="[0,0]"
  [ "$ov" = LAT3 ] && { ov=""; delay="[3,3]"; }
  [ "$ov" = LAT5 ] && { ov=""; delay="[5,5]"; }
  RUNNER="/opt/venv/bin/python -u" timeout 1800 bash scripts/real_world_rl/sim1env/eval_one.sh $g $C $O "${NR[@]}" \
    $E.randomize_arm_sysid.params.delay_range=$delay $ov > $O/$g.log 2>&1
  echo "$(date +%H:%M) $g exit $? $(grep -h '^\[eval_success\] overall' $O/$g.log | tail -2 | tr '\n' ' ')"
done
