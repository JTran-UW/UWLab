#!/bin/bash
# 1-env sim2sim finetune with the standard FlashSAC train.py (base FastSAC recipe; narrow reset by default).
# Requeue-safe: resumes from the newest readable model_*.pt (+ replay_latest.pt) in the run dir, else starts from INIT.
# usage: finetune.sh <run_name> [extra hydra/train.py args...]   env: SEED (0), ITERS (1000), STATE_IDX (158, "" = wide),
#        GAP (2.5), RUNNER ("python -u"; locally "bash run_sif31.sh"), INIT, EXPERT, EXP (sim2sim_1env), LOGGER (wandb), SAVE_EVERY (25),
#        RECIPE: base (10 updates x batch 3072 per episode, actor every 4, constant LRs) | utd1 (160 x 512, actor every 2,
#        min length 100, cosine LRs to 0.5x); both 1M replay
#        NSTEP (3; the expert buffer's metadata n_step must match), AUX: off (no aux loss) | full (pretraining aux: aux_state, mlp head, weight 0.1, all rows) | expert (expert rows only)
set -e
NAME=$1; shift
SEED=${SEED:-0}; ITERS=${ITERS:-1000}; STATE_IDX=${STATE_IDX-158}; GAP=${GAP:-2.5}; RUNNER=${RUNNER:-python -u}
INIT=${INIT:-checkpoints/run5_sparse_m19999/model_19999.pt}
EXPERT=${EXPERT:-experts/omnireset_newton_symppo_ft2500_flashsac_rgbcolor_wristside_sysid_aux_real2sim_v4_armjoints_visrandperstep_sparse.pt}
EXP=${EXP:-sim2sim_1env}; LOGGER=${LOGGER:-wandb}
RUN=logs/flashsac/$EXP/$NAME
case ${RECIPE:-base} in
  base) UPD=10; MB=3072; AUP=4; MINLEN=160; LR_END=3.0e-5 ;;
  utd1) UPD=160; MB=512; AUP=2; MINLEN=100; LR_END=1.5e-5 ;;
  *) echo "unknown RECIPE $RECIPE"; exit 2 ;;
esac
UPD=${UPD_OVR:-$UPD}; MB=${MB_OVR:-$MB}; AUP=${AUP_OVR:-$AUP}; MINLEN=${MINLEN_OVR:-$MINLEN}; LR_END=${LR_END_OVR:-$LR_END}
ER=${ER:-0.75}; ALR=${ALR:-5.0e-6}; MMAP=${MMAP:-false}
echo "[finetune] recipe ${RECIPE:-base}: updates $UPD x batch $MB, actor every $AUP, min length $MINLEN, lr_end $LR_END, expert ratio $ER, actor lr $ALR, mmap $MMAP"
A=agent.algorithm
case ${AUX:-off} in
  off) AUXO=("$A.aux_group=''") ;;
  full) AUXO=($A.aux_group=aux_state $A.aux_head=mlp $A.aux_hidden_dim=256 $A.aux_weight=0.1 $A.aux_expert_only=false) ;;
  expert) AUXO=($A.aux_group=aux_state $A.aux_head=mlp $A.aux_hidden_dim=256 $A.aux_weight=0.1 $A.aux_expert_only=true) ;;
  *) echo "unknown AUX $AUX"; exit 2 ;;
esac
LATEST=$(${PY3:-python3} - "$RUN" <<'PYEOF'
import glob, os, re, sys, zipfile
for p in sorted(glob.glob(os.path.join(sys.argv[1], "model_*.pt")), key=lambda p: -int(re.findall(r"\d+", os.path.basename(p))[0])):
    try:
        zipfile.ZipFile(p).testzip(); print(p); break
    except Exception:
        print(f"skipping unreadable {p}", file=sys.stderr)
PYEOF
)
if [ -n "$LATEST" ]; then START=(--resume_path "$LATEST"); else START=(--resume_path "$INIT" --reset_optimizers); fi
P=env.events.reset_from_reset_states.params
RESET=(); [ -n "$STATE_IDX" ] && RESET=("$P.reset_types=[ObjectAnywhereEEAnywhere]" "$P.probs=[1.0]" "$P.state_indices=[$STATE_IDX]")
export FLASHSAC_NO_PIN=1
exec $RUNNER scripts/reinforcement_learning/flashsac/train.py \
  --task OmniReset-Ur5eRobotiq2f85-RelCartesianOSC-Vision-FlashSAC-WristSide-Sysid-Aux-RGB-Real2SimV4-ArmJoints-VisRand4s-v0 \
  --num_envs 1 --seed "$SEED" --max_iterations "$ITERS" --experiment_name "$EXP" --log_dir_name "$NAME" --logger "$LOGGER" \
  --enable_cameras --no_random_warmup --save_replay --buffer_device cpu "${START[@]}" \
  presets=newton_mjwarp,newton_renderer env.sim.physics.solver_cfg.njmax=400 env.scene.insertive_object=peg \
  env.scene.receptive_object=peghole env.rewards.ee_asset_distance=null env.rewards.dense_success_reward=null \
  env.events.dynamics_gap.params.osc_kp_xyz_scale=$GAP env.events.dynamics_gap.params.osc_kp_rpy_scale=$GAP "${RESET[@]}" \
  agent.algorithm.encoder_num_cameras=2 agent.algorithm.encoder_width=0.55 agent.num_steps_per_env=160 agent.save_interval=${SAVE_EVERY:-25} agent.log_interval=1 \
  agent.algorithm.num_learning_epochs=1 agent.algorithm.num_mini_batches=$UPD agent.algorithm.mini_batch_size=$MB \
  agent.algorithm.actor_update_period=$AUP agent.algorithm.replay_buffer_size=1000000 agent.algorithm.buffer_min_length=$MINLEN \
  agent.algorithm.expert_buffer_path=$EXPERT agent.algorithm.expert_ratio=$ER agent.algorithm.expert_buffer_device=cpu agent.algorithm.expert_buffer_mmap=$MMAP \
  agent.algorithm.learning_rate_init=3.0e-5 agent.algorithm.learning_rate_peak=3.0e-5 agent.algorithm.learning_rate_end=$LR_END \
  agent.algorithm.learning_rate_warmup_steps=0 agent.algorithm.actor_learning_rate=$ALR \
  agent.algorithm.temperature_learning_rate=3.0e-5 agent.algorithm.policy_ema=0.0 "${AUXO[@]}" agent.algorithm.n_steps=${NSTEP:-3} \
  "$@"
