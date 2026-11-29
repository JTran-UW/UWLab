#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
# 1-env sim2sim finetune (finetune.sh) on Hyak's preemptible partitions; every (re)start resumes the run (model + replay).
# SCRIPT=eval_ckpts.sh runs the checkpoint evals instead (no requeue needed; skips finished evals).
# usage: [SEED=0 STATE_IDX=158 GAP=2.5 ITERS=1000 EXP=sim2sim_1env] sbatch --requeue --open-mode=append -p ckpt-all \
#          -A ckpt-weirdlab --gpus=1 -c 8 --mem=64G -t 10:00:00 -J ft_<name> -o <log> submit_hyak.sh <name> [extra overrides]
set -uo pipefail
UWLAB_DIR=${UWLAB_DIR:-/gscratch/weirdlab/profjat/uwlab_rwrl}; SIF=${SIF:-/gscratch/weirdlab/profjat/sif/uwlab_isaaclab31_cu130.sif}
NAME="${1:?run name}"; shift
SCRATCH="${SLURM_TMPDIR:-/tmp}"; CACHE_DIR="$SCRATCH/isaaclab_cache_$SLURM_JOB_ID"; OVERLAY_DIR="$SCRATCH/overlay_$SLURM_JOB_ID"; FAKE_HOME="$SCRATCH/omni_home_$SLURM_JOB_ID"
mkdir -p "$CACHE_DIR" "$FAKE_HOME" "$OVERLAY_DIR/upper" "$OVERLAY_DIR/work"
cp "$HOME/.netrc" "$FAKE_HOME/.netrc" && chmod 600 "$FAKE_HOME/.netrc"
trap 'rm -rf "$CACHE_DIR" "$OVERLAY_DIR" "$FAKE_HOME"' EXIT
W=/workspace/uwlab
echo "[FT] run=$NAME recipe=${RECIPE:-base} aux=${AUX:-off} nstep=${NSTEP:-3} novis=${UWLAB_NOMINAL_VISUALS:-0} expert=${EXPERT:-default} node=$(hostname) start=$(date -Is) restart=${SLURM_RESTART_COUNT:-0} seed=${SEED:-0} state=${STATE_IDX-158} gap=${GAP:-2.5} args=[$*]"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# persistent JIT caches (Warp / Inductor / Triton) per GPU type: each job otherwise recompiles from scratch
GPU_TAG=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr -cs 'A-Za-z0-9' '_')
JIT_DIR=${JIT_CACHE_ROOT:-/gscratch/weirdlab/profjat/jitcache}/$GPU_TAG; mkdir -p "$JIT_DIR"
PYPATH=$W/source/uwlab:$W/source/uwlab_assets:$W/source/uwlab_rl:$W/source/uwlab_tasks:$W/_rsl_rl:$W/_rsl_rl_flashsac
apptainer exec --nv --containall --overlay "$OVERLAY_DIR" \
    --bind "$UWLAB_DIR":$W:rw --bind "$CACHE_DIR":/tmp/isaaclab_cache:rw --bind /dev/shm:/dev/shm \
    --bind "$JIT_DIR":/jitcache:rw --env WARP_CACHE_PATH=/jitcache/warp --env TORCHINDUCTOR_CACHE_DIR=/jitcache/inductor \
    --env TRITON_CACHE_DIR=/jitcache/triton \
    --home "$FAKE_HOME":/root --pwd $W \
    --env TMPDIR=/tmp/isaaclab_cache --env UWLAB_PATH=$W --env OMNI_KIT_ACCEPT_EULA=YES \
    --env WANDB_ENTITY=profjat-university-of-washington --env PYTHONPATH="$PYPATH" \
    --env RUNNER="/opt/venv/bin/python -u" --env PY3=/opt/venv/bin/python \
    --env SEED="${SEED:-0}" --env STATE_IDX="${STATE_IDX-158}" --env GAP="${GAP:-2.5}" --env ITERS="${ITERS:-1000}" \
    --env EXP="${EXP:-sim2sim_1env}" --env LOGGER="${LOGGER:-wandb}" --env SAVE_EVERY="${SAVE_EVERY:-25}" \
    --env RECIPE="${RECIPE:-base}" --env AUX="${AUX:-off}" --env NSTEP="${NSTEP:-3}" \
    --env UWLAB_NOMINAL_VISUALS="${UWLAB_NOMINAL_VISUALS:-0}" \
    ${EXPERT:+--env EXPERT="$EXPERT"} \
    ${UPD_OVR:+--env UPD_OVR="$UPD_OVR"} ${MB_OVR:+--env MB_OVR="$MB_OVR"} ${AUP_OVR:+--env AUP_OVR="$AUP_OVR"} \
    ${MINLEN_OVR:+--env MINLEN_OVR="$MINLEN_OVR"} ${LR_END_OVR:+--env LR_END_OVR="$LR_END_OVR"} \
    ${ER:+--env ER="$ER"} ${ALR:+--env ALR="$ALR"} ${MMAP:+--env MMAP="$MMAP"} \
    "$SIF" bash $W/scripts/real_world_rl/sim1env/${SCRIPT:-finetune.sh} "$NAME" "$@"
rc=$?
echo "[FT] exit=$rc end=$(date -Is)"
exit $rc
