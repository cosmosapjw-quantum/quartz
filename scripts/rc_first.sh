set -euo pipefail
t=${PWD}_run
v=$t/attempt-7
s=$t/scripts
py=./venv/bin/python
bin=$t/bins/rc-v12
u=$PWD/../quartz_v110_release_20261215_run
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
bash "$s/rc_step.sh" C01 'R10, C09 attempt 6 version transition' C02 'Two clean v1.2.0 releases agree and reject stale versions. Frozen S and F boundaries retained.' 'rc_build.sh'
mkdir -p "$v/C02"
cp "$t/attempt-1/C02/callgraph_spec.tsv" "$v/C02/"
"$py" -B "$s/c02_callgraph.py" "$v/C02"
bash "$s/rc_step.sh" C02 C01 C03 'Re-resolve callsites on the release tree. Retain reproductions of unchanged legacy tools.' 'c02_callgraph.py'
mkdir -p "$v/C03"
"$py" -B "$s/c05_schedule.py" > "$v/C03/schedule.log"
"$py" -B "$s/g02_exclusion.py" "$t/attempt-6/G02/raw/positions.json" >> "$v/C03/schedule.log"
cat >"$v/C03/design.md" <<'EOF'
Repeat the exact successful, precommitted C08 and O5 schedules for a release version-only replication. Do not pool samples, change policy, add observations to an old interval or tune to results. Same 7 low confirmation blocks per checkpoint, 192 paired openings by lane, same 6 suites and 4 matched training panels. Both the old successful experiment and the release experiment must retain their respective identities. A failed confirmation requires fresh seeds and openings for any new statistical test. Unchanged Rust source, games, models, controller, Python training and fixed harness contracts. Historical fixtures remain conformance-only.
EOF
bash "$s/rc_step.sh" C03 C02 C04 'Verify schedules and exclusions. Retain all red fixtures and preregister exact version-only replications.' 'c05_schedule.py and g02_exclusion.py'
mkdir -p "$v/C04/raw"
d=$v/C04/raw
tools/release/run_v12.sh "$d" test cpu bash -c 'echo once >> "$QUARTZ_TRIAL/result"'
tools/release/run_v12.sh "$d" test cpu bash -c 'echo once >> "$QUARTZ_TRIAL/result"'
test "$(cat "$d"/test/trial.*/result)" = once
test "$(find "$d" -name result|wc -l)" = 1
"$py" -B -c 'import json,sys,os,subprocess;print(json.dumps(dict(affinity=sorted(os.sched_getaffinity(0)),load=os.getloadavg(),python=sys.version,toolchain=subprocess.check_output(["rustc","-vV"],text=True),queue="GpuQueue(GpuLock) plus ctxc cycle",target="tmpfs isolated clean release builds",threads=1)))' >"$v/C04/run.lock.json"
bash "$s/rc_step.sh" C04 C03 C05 'Recheck idempotent launch and exact toolchain after version transition.' 'run_v12.sh twice'
mkdir -p "$v/C05"
QUARTZ_BIN="$bin" QUARTZ_PROBE="$bin" ./venv/bin/pytest -p no:cacheprovider -q tests/test_v12_evidence.py tests/test_v110_contract.py >"$v/C05/test.log"
bash "$s/rc_step.sh" C05 C04 M01 'Recheck missing visits, failed histories and logging on the shipping binary. Original discovery traces stay immutable.' 'pytest with RC probe'
d=$v/M01
mkdir -p "$d"
m=$(mktemp -d "$t/tmp/auto.XXXXXX")
ln -s "$t/attempt-1/M01/raw" "$m/raw"
./venv/bin/python -B "$s/m01_fit.py" "$m/raw/cost.npz" >"$m/fit.json"
cmp "$m/fit.json" "$t/attempt-1/M01/fit.json"
./venv/bin/python -B "$s/m01_score.py" "$m"
for f in autosim.jsonl information.json;do cmp "$m/$f" "$t/attempt-1/M01/$f"; mv "$m/$f" "$d/";done
mv "$m/fit.json" "$d/"
unlink "$m/raw"; rmdir "$m"
bash $s/rc_step.sh M01 C05 M02 'Recover both native AutoSim attempts and replicate residual scores exactly, child still rejected' 'm01_fit.py and m01_score.py on immutable original arrays'
mkdir -p "$v/M02/raw"
./venv/bin/python -B "$s/m02_check.py" "$v/M02/raw" "$u/v12/prof/workload_vp.jsonl" "$u"/bins/*e02* "$t/bins/rc-v12"
bash $s/rc_step.sh M02 C05 M03 'Re-run fixed work on both clean binaries, all normal warm cold decision fields checked' 'm02_check.py raw workload_vp.jsonl v110 rc-v12'
