set -euo pipefail
t=${PWD}_run
s=$t/scripts
b=/mnt/extdrive/QuartzResearch/quartz_v12_convergence_backups
e=$PWD/../quartz_v12_convergence_evidence_20261215
y=$t/attempt-7
py=./venv/bin/python
step=$1
[[ $step == A02 || $step == P02 ]]
d=$y/$step
"$py" -B "$s/rc_bind.py" "$step"
mkdir -p "$d/raw"
"$py" -B "$s/restore_check.py" "$b" "$e" >"$d/backup.json"
dest=$b/release
if [[ $step == A02 ]];then
    if test ! -e "$dest/approval.json";then cp "$y/A01/approval.json" "$dest/";fi
    cmp "$y/A01/approval.json" "$dest/approval.json"
    if test ! -e "$dest/release-assets.sha256";then
        (cd "$dest"; sha256sum quartz-release.tar.gz SBOM.json SHA256SUMS approval.json >release-assets.sha256)
    fi
else
    dest=$(mktemp -d /dev/shm/download12.XXXXXXXX)
    trap 'case "$dest" in /dev/shm/download12.????????) ./venv/bin/python -B -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$dest";; esac' EXIT
    gh release download v1.2.0 -R cosmosapjw-quantum/quartz --dir "$dest"
    test "$(find "$dest" -type f|wc -l)" = 5
    for f in "$b/release/"*;do cmp "$f" "$dest/$(basename "$f")";done
    test "$(git ls-remote origin 'refs/tags/v1.2.0^{}'|cut -f1)" = "$(git rev-parse HEAD)"
fi
(cd "$dest"; sha256sum --quiet -c release-assets.sha256; sha256sum --quiet -c SHA256SUMS)
cmp "$y/A01/approval.json" "$dest/approval.json"
"$py" -B "$s/gpu_ticket.py" bash "$s/install12.sh" "$dest" "$d/raw" >"$d/raw/install.log" 2>&1
"$py" -B - "$dest" "$y" "$step" <<'PY'
from pathlib import Path
import json,hashlib,sys
dest,y=map(Path,sys.argv[1:3]);stage=sys.argv[3]
d=y/stage
def read(p):return json.loads(p.read_text())
def digest(f):
    with f.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
r=read(y/'A01/approval.json')
assert r['verdict']=='PRODUCTION_RELEASE_APPROVED' and len(r['clauses'])==51 and not r['P0'] and not r['P1']
assert read(d/'backup.json')['all_verified']
files={f.name:digest(f) for f in dest.iterdir()}
assert set(files)=={'quartz-release.tar.gz','SBOM.json','SHA256SUMS','approval.json','release-assets.sha256'}
o=dict(commit=r['commit'],binary=r['binary'],assets=files,source=read(y/'C10/rc.json')['source'],sequence=read(d/'raw/switch.json'),inner_checksums=True,outer_checksums=True,cpu=True,gpu=True,rollback=True)
if stage=='A02':
    o.update(status='RC_VERIFIED')
    name='restore'
else:
    assert files==read(y/'A02/restore.json')['assets']==read(y/'P01/publish.json')['assets']
    o.update(url=read(y/'P01/publish.json')['url'],download_verified=True,final_backup='see subsequent P02 ledger record')
    name='postrelease'
(d/(name+'.json')).write_text(json.dumps(o,indent=2))
PY
