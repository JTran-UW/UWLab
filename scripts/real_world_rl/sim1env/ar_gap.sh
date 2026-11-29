#!/bin/bash
# Action-ranking transfer for one gap (branch_eval.py --mode actions): source trajectory, then every 2nd of 50 states x
# 8 candidate actions x 64 branches, 2 concurrent processes; requeue-safe. usage (SCRIPT=ar_gap.sh): ar_gap.sh <gap>
GAP_NAME=$1
C=checkpoints/run5_sparse_m19999/model_19999.pt
O=runs/action_rank/$GAP_NAME; mkdir -p $O
export UWLAB_NOMINAL_VISUALS=1 FLASHSAC_NO_PIN=1
run() { timeout ${PROC_TIMEOUT:-12600} /opt/venv/bin/python -u scripts/real_world_rl/value_transfer/branch_eval.py \
  --checkpoint $C --visualizer none --gap $GAP_NAME --out $O "$@"; }
[ -f $O/source.pt ] || { run --mode source > $O/source.log 2>&1; echo "$(date +%H:%M) source exit $? $(grep -E '^\[branch_eval\] source' $O/source.log)"; }
[ -f $O/source.pt ] || exit 1
for st in 0:50:4 2:50:4; do
  ( run --mode actions --states $st --cand 8 --branches 64 --horizon ${HORIZON:-300} >> $O/actions_${st%%:*}.log 2>&1
    echo "$(date +%H:%M) $st exit $? $(grep -c '^\[actions\]' $O/actions_${st%%:*}.log) states" ) &
done
wait
