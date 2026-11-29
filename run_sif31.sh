#!/bin/bash
# Run one python script from this tree in Yanda's Isaac Sim 6.1 / Newton 1.5.2 SIF (uwlab_isaaclab31_cu130.sif, own overlay); the tree is bound at
# /workspace/uwlab and at its own path (its cfgs use absolute local paths). usage: bash run_sif.sh <script> <args...>
set -uo pipefail
E=$(cd "$(dirname "$0")" && pwd); SIF=${SIF:-$HOME/sif/uwlab_isaaclab31_cu130.sif}
R=$E/.sif_run31; mkdir -p "$R/cache" "$R/home" "$R/overlay/upper" "$R/overlay/work"
[ -f "$R/home/.netrc" ] || { cp "$HOME/.netrc" "$R/home/.netrc" 2>/dev/null && chmod 600 "$R/home/.netrc"; }
W=/workspace/uwlab
PYPATH=$W/source/uwlab:$W/source/uwlab_assets:$W/source/uwlab_rl:$W/source/uwlab_tasks:$W/_rsl_rl:$W/_rsl_rl_flashsac
SCRIPT=$1; shift
# apptainer --nv does not pass NVIDIA's NGX library (RTX DLSS/denoising) on every host's nvliblist
NGX=""
for f in /usr/lib/x86_64-linux-gnu/libnvidia-ngx.so.1 /usr/lib/x86_64-linux-gnu/libnvidia-ngx.so.*.*; do
    [ -e "$f" ] && NGX="$NGX --bind $f:/.singularity.d/libs/$(basename $f)"
done
CVD=""; [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && CVD="--env CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
for v in $(compgen -e | grep -E "^(UWLAB|FLASHSAC)_"); do CVD="$CVD --env $v=${!v}"; done
exec apptainer exec --nv --containall $CVD --overlay "$R/overlay" $NGX \
    --bind "$E":$W:rw --bind "$E":"$E":rw --bind "$R/cache":/tmp/isaaclab_cache:rw --bind /dev/shm:/hostshm \
    --home "$R/home":/root --pwd $W \
    --env TMPDIR=/tmp/isaaclab_cache --env UWLAB_PATH=$W --env OMNI_KIT_ACCEPT_EULA=YES --env PYTHONPATH="$PYPATH" \
    --env WANDB_ENTITY=profjat-university-of-washington --env FLASHSAC_NO_PIN="${FLASHSAC_NO_PIN:-}" \
    "$SIF" /opt/venv/bin/python -u $W/$SCRIPT "$@"
