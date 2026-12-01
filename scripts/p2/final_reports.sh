#!/usr/bin/env bash
# Report tables for one stratum (dev1 dev2 confirm m1 ext transfer) or all.
# Output: results_p2/report_<stratum>.md (pooled + per checkpoint), plus the
# pre-registered verdict, frontiers and same-position counterfactuals.
set -u
cd "$(dirname "$0")/../.."
PY=/home/cosmosapjw/quantum/research/quartz_p2_env_20261201/bin/python
one() {
  local s=$1
  ls results_p2/$s/*.jsonl > /dev/null 2>&1 || return 0
  {
    echo "## $s (pooled)"
    $PY scripts/p2/p2report.py --json results_p2/report_$s.json results_p2/$s/*.jsonl
    echo
    echo "## $s (per checkpoint)"
    $PY scripts/p2/p2report.py --by-model results_p2/$s/*.jsonl
  } > results_p2/report_$s.md 2>&1
  case $s in
    confirm)
      $PY scripts/p2/prereg_verdict.py results_p2/confirm docs/research/quartz_p2_native_20261201/PREREG.json > results_p2/confirm/VERDICT.json
      [ -f results_p2/confirm/SH_64__vs__A1_64.jsonl ] && python3 scripts/p2/counterfactual_sh.py results_p2/confirm/SH_64__vs__A1_64.jsonl > results_p2/counterfactual_sh_confirm.json
      ;;
    heldout)
      $PY scripts/p2/prereg_verdict_heldout.py results_p2/heldout docs/research/quartz_p2_native_20261201/PREREG_HELDOUT.json > results_p2/heldout/VERDICT.json
      ;;
    transfer)
      $PY scripts/p2/frontier.py $(ls results_p2/transfer/*__vs__A1_64.jsonl | grep -v "/SH_") > results_p2/frontier_transfer.md 2> results_p2/frontier_transfer.json
      python3 scripts/p2/counterfactual_sh.py results_p2/transfer/SH_64__vs__A1_64.jsonl > results_p2/counterfactual_sh_transfer.json
      ;;
  esac
  echo "report $s done"
}
if [ $# -eq 0 ]; then set -- dev1 dev2 confirm m1 ext transfer; fi
for s in "$@"; do one "$s"; done
