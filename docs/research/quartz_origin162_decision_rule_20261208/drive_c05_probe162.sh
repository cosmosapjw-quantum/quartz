#!/bin/bash
# C05 concurrency probe (NEXT162 item 2): go5_cn, 1 ns CPU budget, 2,000 queries per copy, no profiler;
# V2 (Origin161 executable) and V2 + lazy buckets (C02 executable) alternated at 1, 8 and 16 simultaneous copies.
set -uo pipefail
D=/home/cosmosapjw/quantum/research/quartz_origin162_decision_rule_20261208/docs/research/quartz_origin162_decision_rule_20261208
PY=/home/cosmosapjw/quantum/research/quartz_origin159_compact_search_20261207/venv/bin/python
cd "$D"
for copies in 1 8 16; do
  for arm in v2 lazy; do
    echo "PROBE_START $arm $copies $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
    ENTRYPERF_ARM=$arm ENTRYPERF_PERF=0 ENTRYPERF_SUFFIX=_c05 "$PY" -B probe_entryperf162.py "$copies" 2000
  done
done
echo "PROBE_DONE $(date +%T)"
