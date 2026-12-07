#!/usr/bin/env bash
# C09 concurrency probe for go5_cn (V2 vs package V): the first seed's 32 games, run as 1, 8 and 16 simultaneous
# copies on an otherwise quiet machine, to test whether the main run's concurrency explains its go5_cn result.
set -u
D=/home/cosmosapjw/quantum/research/quartz_origin161_distill_deploy_20261207/docs/research/quartz_origin161_distill_deploy_20261207
P=/home/cosmosapjw/quantum/research/quartz_origin159_compact_search_20261207/venv/bin/python
cd "$D"
for n in 1 8 16; do
  echo "COND $n start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)"
  for i in $(seq 0 $((n-1))); do
    "$P" -B diag_go5_161.py 1595101 "_c${n}_${i}" > /tmp/diag_go5_c${n}_${i}.log 2>&1 &
  done
  wait
  echo "COND $n end $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)"
  cat /tmp/diag_go5_c${n}_*.log | grep DIAG_GO5
done
echo DIAG_DONE
