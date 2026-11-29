#!/bin/bash
# Deterministic success (eval_success.py, 128 envs x 8 rounds = 1,024 episodes) of a finetune run's checkpoints:
# init (episode 0) + model_<k> for k in 100..900 + the final model, on state STATE_IDX (if set) and on all resets under
# the gap, plus all resets without the gap for init and final. Skips existing results; requeue-safe.
# usage: eval_ckpts.sh <run_name>   env: STATE_IDX (158, "" = wide-only), GAP (2.5), EXP (sim2sim_1env), RUNNER, INIT
set -e
NAME=$1; STATE_IDX=${STATE_IDX-158}; GAP=${GAP:-2.5}; EXP=${EXP:-sim2sim_1env}; RUNNER=${RUNNER:-python -u}
INIT=${INIT:-checkpoints/run5_sparse_m19999/model_19999.pt}
RUN=logs/flashsac/$EXP/$NAME; OUT=$RUN/evals; mkdir -p "$OUT"
P=env.events.reset_from_reset_states.params
BASE=(presets=newton_mjwarp,newton_renderer env.sim.physics.solver_cfg.njmax=400 env.scene.insertive_object=peg
      env.scene.receptive_object=peghole env.rewards.ee_asset_distance=null env.rewards.dense_success_reward=null
      agent.algorithm.encoder_num_cameras=2 agent.algorithm.encoder_width=0.55 "agent.algorithm.aux_group=''"
      agent.algorithm.policy_ema=0.0)
GAPO=(env.events.dynamics_gap.params.osc_kp_xyz_scale=$GAP env.events.dynamics_gap.params.osc_kp_rpy_scale=$GAP)
NARROW=("$P.reset_types=[ObjectAnywhereEEAnywhere]" "$P.probs=[1.0]" "$P.state_indices=[$STATE_IDX]")
FINAL=$(ls $RUN/model_*.pt | sed 's/.*model_\([0-9]*\).pt/\1/' | sort -n | tail -1)
ev() {  # <out tag> <checkpoint> <overrides...>
  local out=$OUT/$1.json ck=$2; shift 2
  [ -f "$out" ] && return 0
  $RUNNER scripts/reinforcement_learning/flashsac/eval_success.py --task \
    OmniReset-Ur5eRobotiq2f85-RelCartesianOSC-Vision-FlashSAC-WristSide-Sysid-Aux-RGB-Real2SimV4-ArmJoints-VisRand4s-v0 \
    --checkpoint "$ck" --out "$out" --num_envs 128 --rounds 8 --seed 7 --visualizer none "${BASE[@]}" "$@" \
    | grep -E "^\[eval_success\] overall"
}
for k in 0 100 200 300 400 500 600 700 800 900 $FINAL; do
  [ "$k" = 0 ] && ck=$INIT || ck=$RUN/model_$k.pt
  [ -f "$ck" ] || continue
  tag=$(printf "ep%05d" "$k")
  [ -n "$STATE_IDX" ] && ev ${tag}_gap "$ck" "${GAPO[@]}" "${NARROW[@]}"
  ev ${tag}_widegap "$ck" "${GAPO[@]}"
  { [ "$k" = 0 ] || [ "$k" = "$FINAL" ]; } && ev ${tag}_nogap "$ck"
done
