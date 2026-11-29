#!/bin/bash
# Success of one checkpoint (eval_success.py, 64 envs x 2 rounds = 128 episodes per mode) at state 158 with training-style
# fresh per-step noise ("iid") and the mean action ("mean"); skips existing results.
# usage (via submit_hyak.sh SCRIPT=eval_one.sh): eval_one.sh <tag> <checkpoint> <out_dir> [gap overrides...]
TAG=$1; CK=$2; OUT=$3; shift 3
mkdir -p "$OUT"
P=env.events.reset_from_reset_states.params
BASE=(presets=newton_mjwarp,newton_renderer env.sim.physics.solver_cfg.njmax=400 env.scene.insertive_object=peg
      env.scene.receptive_object=peghole env.rewards.ee_asset_distance=null env.rewards.dense_success_reward=null
      agent.algorithm.encoder_num_cameras=2 agent.algorithm.encoder_width=0.55 "agent.algorithm.aux_group=''"
      agent.algorithm.policy_ema=0.0 "$P.reset_types=[ObjectAnywhereEEAnywhere]" "$P.probs=[1.0]" "$P.state_indices=[158]")
for mode in iid mean; do
  out=$OUT/${TAG}_$mode.json
  [ -f "$out" ] && continue
  ${RUNNER:-python -u} scripts/reinforcement_learning/flashsac/eval_success.py --task \
    OmniReset-Ur5eRobotiq2f85-RelCartesianOSC-Vision-FlashSAC-WristSide-Sysid-Aux-RGB-Real2SimV4-ArmJoints-VisRand4s-v0 \
    --checkpoint "$CK" --out "$out" --num_envs 64 --rounds 2 --seed 7 --noise $mode --visualizer none "${BASE[@]}" "$@" \
    | grep -E "^\[eval_success\] (overall|rollout noise)"
done
