set -euo pipefail
t=${PWD}_run
s=$t/scripts
y=$t/attempt-7
h=$y/C09
r=$h/raw
mkdir -p "$r"
py=./venv/bin/python
u=$PWD/../quartz_v110_release_20261215_run
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export Q169_PREV=$t/restore168 Q173_PREV168=$t/restore168 Q173_RUN167=$u/staging/run167 Q173_RUN171=$u/assets/models
export QUARTZ_BIN=$t/bins/rc-v12 QUARTZ174_BIN=$t/bins/rc-v12 QUARTZ_PROBE=$t/bins/rc-v12 QUARTZ174_RUN=$r/pytest_run
mkdir -p "$QUARTZ174_RUN"
"$py" -B "$s/rc_bind.py" C09
"$py" -B "$s/rc_recheck_wire.py" >"$h/wire.json"
"$py" -B "$s/review_games.py" "$y/G01" "$y/G02" >"$h/games.json"
"$py" -B "$s/gpu_ticket.py" ./venv/bin/pytest -v -p no:cacheprovider tests/test_adversarial_audit_20261213.py >"$r/audit.log" 2>&1
grep 'test_rapfi_yxshowforbid_dense_board_parity PASSED' "$r/audit.log"
grep '14 passed' "$r/audit.log"
"$py" -B "$s/renju12.py" "$r/renju.json"
CUDA_VISIBLE_DEVICES='' ./venv/bin/pytest -v -p no:cacheprovider tests/test_v12_evidence.py tests/test_v110_contract.py >"$r/contract.log" 2>&1
grep '50 passed' "$r/contract.log"
git research cargo test --release --offline --locked mcts::tt::tests::batch_grouping_matches_v11_sequence -- --exact >"$r/tt.log" 2>&1
grep '1 passed; 0 failed' "$r/tt.log"
git diff --exit-code aa2e1332 HEAD -- src/games
git diff --exit-code b66c0388 HEAD -- quartz_idea_foundry_skeleton.patch quartz_idea_foundry_skeleton.zip
git diff --exit-code d62739947 HEAD -- src/mcts/controller166.rs src/mcts/observer166.rs tools/quartz174/train.py
"$py" -B - "$y" <<'PY'
import hashlib,sys,json,subprocess
from pathlib import Path
y=Path(sys.argv[1])
e=Path('../quartz_v12_convergence_evidence_20261215/runs/v12conv/attempt-7')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
r={}
for node in 'C01 C02 C03 C04 C05 M01 M02 M03 C06 C07 C08 G01 G02'.split():
    m=e/node/'raw_manifest.sha256'
    files=m.read_text().splitlines()
    assert files
    for line in files:
        h,f=line.split('  ',1)
        assert sha(y/node/f)==h,(node,f)
    r[node]=dict(count=len(files),sha256=sha(m))
h=y/'C09'
w=json.loads((h/'wire.json').read_text())
g=json.loads((h/'games.json').read_text())
assert g['training_games']==1512 and g['lower95']>=.48
assert len(w['p8'])==2 and len(w['withdrawn'])==2
d=dict(manifests=r,wire=w,games=g,review=['History overlay, legal masks, paired virtual traces and disjoint confirmation resampling independently decoded.','Game replies traced through terminal sign and training labels. Shipping controller, observer, training objective and rules unchanged.','Reserve diagnostic does not certify strength. No new weights promoted.','Scope excludes per-stage stall attribution, shared-load deadline guarantees and training improvement.'],P0=[],P1=[],release=False)
(h/'review.json').write_text(json.dumps(d,indent=1))
print(sum(x['count'] for x in r.values()))
PY
