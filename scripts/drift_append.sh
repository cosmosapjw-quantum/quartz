#!/bin/bash
# Append one round's drift check to the cumulative drift.md (started from N00's) and copy the result into
# the node directory.   drift_append.sh NODE ATTEMPT TEXT_FILE
set -euo pipefail
RUN=$HOME/quantum/research/quartz_v12_convergence_20261215_run
NODE=$1; K=$2; TXT=$3
[ -f $RUN/drift.md ] || cp $RUN/attempt-1/N00/drift.md $RUN/drift.md
{ echo; echo "## $NODE (attempt $K, $(date -u +%FT%TZ))"; echo; cat $TXT; } >> $RUN/drift.md
cp $RUN/drift.md $RUN/attempt-$K/$NODE/drift.md
