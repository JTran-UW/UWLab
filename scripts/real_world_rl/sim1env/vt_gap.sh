#!/bin/bash
# Value-transfer run for one gap (branch_eval.py): source trajectory, then 50 states x 128 branches in blocks of 4,
# 2 concurrent; skips finished pieces (requeue-safe). usage (via submit_hyak.sh SCRIPT=vt_gap.sh): vt_gap.sh <gap>
GAP_NAME=$1
C=checkpoints/run5_sparse_m19999/model_19999.pt
O=runs/value_transfer/$GAP_NAME; mkdir -p $O
export UWLAB_NOMINAL_VISUALS=1 FLASHSAC_NO_PIN=1
run() { timeout 1800 /opt/venv/bin/python -u scripts/real_world_rl/value_transfer/branch_eval.py --checkpoint $C \
  --visualizer none --gap $GAP_NAME --out $O "$@"; }
[ -f $O/source.pt ] || { run --mode source > $O/source.log 2>&1; echo "$(date +%H:%M) source exit $? $(grep -E '^\[branch_eval\] source' $O/source.log)"; }
[ -f $O/source.pt ] || exit 1
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); PAR=2; [ "$MEM" -lt 20000 ] && PAR=1
for i in $(seq 0 4 48); do
  j=$((i + 4)); [ $j -gt 50 ] && j=50
  [ -f $O/branch_${i}_${j}.pt ] && continue
  ( run --mode branch --states $i:$j > $O/branch_$i.log 2>&1
    echo "$(date +%H:%M) $i:$j exit $? $(grep -E 'env-steps/s' $O/branch_$i.log | tail -1 | grep -oE '[0-9]+ env-steps/s')" ) &
  while [ $(jobs -rp | wc -l) -ge $PAR ]; do sleep 5; done
done
wait
n=$(ls $O/branch_*.pt 2>/dev/null | wc -l); echo "$(date +%H:%M) done: $n/13 blocks"; [ $n -ge 13 ]
