#!/bin/bash
# C09 low-load replicate (decided before any game score was computed): the lanes where V2's median entry in the
# protocol run (8 workers beside the C08 build) is at least half the move budget, replayed with the same openings,
# seeds and budgets by 2 workers after the protocol run has finished. NEXT162 section 3 forbids reading V2-vs-V3
# games at budgets below the entry cost under contention without such a check.
set -uo pipefail
D=/home/cosmosapjw/quantum/research/quartz_origin162_decision_rule_20261208/docs/research/quartz_origin162_decision_rule_20261208
R=/home/cosmosapjw/quantum/research/quartz_origin162_decision_rule_run_20261208
PY=/home/cosmosapjw/quantum/research/quartz_origin159_compact_search_20261207/venv/bin/python
until grep -q "COMMAND162 games" "$R/logs/games162.log"; do sleep 20; done
echo "LOWLOAD_START $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
cd "$D"
GAMES162_OUT=games162_lowload "$PY" -B games162.py --workers 2 \
  --lane go5_cn --lane go9_cn --lane go9_jp --lane gomoku7 --lane gomoku9 --lane gravity_connect4 --lane hex5 --lane tictactoe
echo "LOWLOAD_DONE $(date +%T)"
