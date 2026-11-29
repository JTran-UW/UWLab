#!/bin/bash
# Source-domain (training DR, visual randomization on, full reset distribution, no gap) FlashSAC-RGB finetune of run5
# with potential-based shaping r += gamma Phi(s') - Phi(s), Phi = frozen run5 V (agent.algorithm.pbrs_coef=1).
# Requeue-safe: resumes the newest readable model_*.pt in the run dir, else starts from INIT with fresh optimizers.
# usage (via submit_hyak.sh SCRIPT=pbrs_source_ft.sh, or directly): pbrs_source_ft.sh <run_name> [extra overrides]
# env: NENV (512), ITERS (20000), UPD (updates / iteration, 2), LR (critic/encoder peak 1e-4, cosine to LR_END 1e-5),
#      ALR (actor 1e-5), RB (replay size 300000), BUFMIN (10240), EXP (pbrs_source_ft), LOGGER (tensorboard), RUNNER
set -e
NAME=$1; shift
RUNNER=${RUNNER:-python -u}; EXP=${EXP:-pbrs_source_ft}; RUN=logs/flashsac/$EXP/$NAME
INIT=${INIT:-checkpoints/run5_sparse_m19999/model_19999.pt}
EXPERT=${EXPERT:-experts/omnireset_newton_symppo_ft2500_flashsac_rgbcolor_wristside_sysid_aux_real2sim_v4_armjoints_visrandperstep_sparse.pt}
LATEST=$(${PY3:-python3} - "$RUN" <<'PYEOF'
import glob, os, re, sys, zipfile
for p in sorted(glob.glob(os.path.join(sys.argv[1], "model_*.pt")), key=lambda p: -int(re.findall(r"\d+", os.path.basename(p))[0])):
    try:
        zipfile.ZipFile(p).testzip(); print(p); break
    except Exception:
        print(f"skipping unreadable {p}", file=sys.stderr)
PYEOF
)
if [ -n "$LATEST" ]; then START=(--resume_path "$LATEST"); IT0=$(( $(basename "$LATEST" | grep -oE '[0-9]+') + 1 ));
else START=(--resume_path "$INIT" --reset_optimizers); IT0=0; fi
# the replay buffer is not checkpointed: let the loaded policy refill it before any update (cold-buffer collapse)
GATE=$(( IT0 + ${WARM_ITERS:-320} ))
A=agent.algorithm
echo "[pbrs_source_ft] $NAME: envs ${NENV:-512} iters ${ITERS:-20000} upd ${UPD:-2} lr ${LR:-1e-4}->${LR_END:-1e-5} alr ${ALR:-1e-5} start ${START[*]} (updates from iteration $GATE)"
exec $RUNNER scripts/reinforcement_learning/flashsac/train.py \
  --task OmniReset-Ur5eRobotiq2f85-RelCartesianOSC-Vision-FlashSAC-WristSide-Sysid-Aux-RGB-Real2SimV4-ArmJoints-VisRand4s-v0 \
  --num_envs ${NENV:-512} --seed ${SEED:-1} --max_iterations ${ITERS:-20000} --experiment_name "$EXP" --log_dir_name "$NAME" \
  --logger ${LOGGER:-tensorboard} --enable_cameras --no_random_warmup "${START[@]}" \
  presets=newton_mjwarp,newton_renderer env.sim.physics.solver_cfg.njmax=400 env.scene.insertive_object=peg \
  env.scene.receptive_object=peghole env.rewards.ee_asset_distance=null env.rewards.dense_success_reward=null \
  agent.num_steps_per_env=1 agent.start_training=$GATE agent.save_interval=${SAVE_EVERY:-500} agent.log_interval=${LOG_EVERY:-50} \
  $A.encoder_num_cameras=2 $A.encoder_width=0.55 $A.num_learning_epochs=1 $A.num_mini_batches=${UPD:-2} \
  $A.mini_batch_size=1024 $A.n_steps=3 $A.gamma=0.99 $A.replay_buffer_size=${RB:-300000} \
  $A.buffer_min_length=${BUFMIN:-10240} $A.expert_buffer_path=$EXPERT $A.expert_ratio=0.05 \
  $A.learning_rate_init=${LR:-1e-4} $A.learning_rate_peak=${LR:-1e-4} $A.learning_rate_end=${LR_END:-1e-5} \
  $A.learning_rate_warmup_steps=0 $A.actor_learning_rate=${ALR:-1e-5} $A.policy_ema=0.0001 \
  $A.aux_group=aux_state $A.aux_head=mlp $A.aux_hidden_dim=256 $A.aux_weight=0.1 \
  $A.pbrs_coef=${PBRS_COEF:-1.0} "$@"
