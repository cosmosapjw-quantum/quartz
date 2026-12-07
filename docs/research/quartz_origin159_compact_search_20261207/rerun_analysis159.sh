#!/bin/bash
# Re-run the final analysis with the stable per-lane bootstrap seed, twice under different
# PYTHONHASHSEED values, and confirm byte-identical output before the review and checks.
set -euo pipefail
W=/home/cosmosapjw/quantum/research/quartz_origin159_compact_search_20261207
D=$W/docs/research/quartz_origin159_compact_search_20261207
RUN=/home/cosmosapjw/quantum/research/quartz_origin159_compact_search_run_20261207
P=$W/venv/bin/python
cd "$D"
mkdir -p "$RUN/learning159/superseded"
cp -p "$RUN/learning159/ANALYSIS159.json" "$RUN/learning159/superseded/ANALYSIS159_pythonhash_seed.json"
cp -p "$RUN/learning159/REVIEW159.json" "$RUN/learning159/superseded/REVIEW159_pythonhash_seed.json"
PYTHONHASHSEED=1 "$P" -B analysis159.py > "$RUN/learning159/logs/analysis159_final_s1.log" 2>&1
cp "$RUN/learning159/ANALYSIS159.json" /tmp/analysis159_s1.json
PYTHONHASHSEED=2 "$P" -B analysis159.py > "$RUN/learning159/logs/analysis159_final_s2.log" 2>&1
A=$(sha256sum < /tmp/analysis159_s1.json | cut -d' ' -f1)
B=$(sha256sum < "$RUN/learning159/ANALYSIS159.json" | cut -d' ' -f1)
echo "ANALYSIS_SHA s1=$A s2=$B"
test "$A" = "$B"
"$P" -B review159.py
"$P" -B figdata159.py
"$P" -B check_C07_C09.py C07 | cut -c1-300
"$P" -B check_C07_C09.py C09 | cut -c1-300
echo RERUN159_DONE
