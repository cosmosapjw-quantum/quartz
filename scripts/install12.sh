set -euo pipefail
t=${PWD}_run
b=/mnt/extdrive/QuartzResearch/quartz_v12_convergence_backups
y=$t/attempt-7
dest=$(realpath "$1")
out=$(realpath "$2")
u=$PWD/../quartz_v110_release_20261215_run/release
py=$PWD/venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
w=$(mktemp -d /dev/shm/restore12.XXXXXXXX)
trap 'case "$w" in /dev/shm/pack12.????????|/dev/shm/qa12.????????|/dev/shm/restore12.????????) ./venv/bin/python -B -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$w";; esac' EXIT
"$py" -B - "$dest" "$y/C10/rc.json" <<'PY'
import hashlib,json,sys
from pathlib import Path
d,r=map(Path,sys.argv[1:])
for file,h in json.loads(r.read_text())['artifacts'].items():
    with (d/file).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h
PY
(cd "$u" && echo 'bbbc8d3c23bef178aec38dd8262fcf4f50d92cb1f6d4ec6f53caafc012397166  quartz-release.tar.gz'|sha256sum -c -)
for version in 1.2.0 1.1.0;do
    pkg=$dest
    if test "$version" = 1.1.0;then pkg=$u;fi
    (cd "$pkg"; sha256sum --quiet -c SHA256SUMS)
    d=$w/$version
    mkdir -p "$d/tree" "$d/work"
    tar -xzf "$pkg/quartz-release.tar.gz" -C "$d"
    (cd "$d"; sha256sum -c --quiet CHECKSUMS.txt; tar -xf source/quartz-source.tar -C tree)
    src=2cf67f9b14be72e47a03e8064bb44ad38b49ecad
    if test "$version" = 1.1.0;then src=d62739947d4f12ec414b863e4608133bcf973ce9;fi
    git archive "$src" | cmp - "$d/source/quartz-source.tar"
done
cmp "$w/1.2.0/CHECKSUMS.txt" "$y/C10/CHECKSUMS.txt"
cmp "$w/1.2.0/SBOM.json" "$dest/SBOM.json"
cmp "$w/1.2.0/gpu_smoke.py" "$t/scripts/smoke12.py"
(cd "$dest"; sha256sum --quiet -c release-assets.sha256)
for n in 1 2 3;do
    ver=1.2.0
    if test "$n" = 2;then ver=1.1.0;fi
    ln -s "$w/$ver" "$w/next"
    mv -T "$w/next" "$w/current"
    (cd "$w/current"; timeout 120 "$py" -I -B "$w/1.2.0/gpu_smoke.py" "$ver") >"$out/$n.json"
done
"$py" -B - "$out" "$y/C10/rc.json" <<'PY'
import sys,json
from pathlib import Path
o,r=map(Path,sys.argv[1:])
expected=json.loads(r.read_text())
seq=[json.loads((o/f'{i}.json').read_text().strip().splitlines()[-1]) for i in (1,2,3)]
assert [x['binary'] for x in seq]==[expected['binary'],'e02c77368e3260c054d512059ca977eff39a137b48fe51d11246dd5a2ee6d819',expected['binary']]
for x in seq:
    assert {m['evaluator_sha256'] for m in x['gpu']}==set(expected['models'].values())
    assert all(m['observer_sha256'] in expected['observers'].values() for m in x['gpu'])
print(json.dumps(seq,indent=1))
(o/'switch.json').write_text(json.dumps(seq,indent=1))
PY
