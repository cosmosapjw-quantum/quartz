set -euo pipefail
t=${PWD}_run
y=$t/attempt-7
u=$PWD/../quartz_v110_release_20261215_run
b=/mnt/extdrive/QuartzResearch/quartz_v12_convergence_backups
mountpoint -q /mnt/extdrive
test "$(git rev-parse HEAD)" = 2cf67f9b14be72e47a03e8064bb44ad38b49ecad
test ! -e "$b/release"
./venv/bin/python -B "$t/scripts/rc_bind.py" C10
w=$(mktemp -d /dev/shm/pack12.XXXXXXXX)
trap 'case "$w" in /dev/shm/pack12.????????|/dev/shm/qa12.????????|/dev/shm/restore12.????????) ./venv/bin/python -B -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$w";; esac' EXIT
p=$w/pkg
mkdir -p "$p"/{bin,source,licenses} "$w/out"
install -m755 "$t/bins/rc-v12" "$p/bin/mcts_demo"
cp -r "$u/assets/"{models,observers} "$p/"
chmod 644 "$p/"{models,observers}/*
git archive --format=tar -o "$p/source/quartz-source.tar" HEAD
tar -xf "$p/source/quartz-source.tar" -C "$p" docs/production CHANGELOG.md LICENSE Cargo.lock
git research cargo metadata --offline --locked --format-version 1 --filter-platform x86_64-unknown-linux-gnu >"$w/deps"
./venv/bin/python -B - "$p" "$w/deps" "$y" <<'PY'
import json,sys,hashlib,shutil,tomllib,subprocess
from pathlib import Path
p,m,y=map(Path,sys.argv[1:])
def sha(f):
    with f.open('rb') as r:return hashlib.file_digest(r,'sha256').hexdigest()
info=json.loads((y/'C08/inputs.json').read_text())
for k in ('models','observers'):
    assert {f.name:sha(f) for f in (p/k).iterdir()}==info[k]
assert sha(p/'bin/mcts_demo')==info['candidate']
lock={(x['name'],x['version']):x.get('checksum') for x in tomllib.loads((p/'Cargo.lock').read_text())['package']}
components=[]
for row in json.loads(m.read_text())['packages']:
    n,v=row['name'],row['version']
    if n=='mcts_demo':
        assert v=='1.2.0'
        continue
    h=lock[n,v]
    assert h and row['license']
    root=Path(row['manifest_path']).parent
    dest=p/'licenses'/(n+'-'+v)
    dest.mkdir()
    for f in sorted(root.iterdir()):
        if f.is_file() and f.name.startswith(('LICENSE','NOTICE','COPYING','COPYRIGHT')):shutil.copyfile(f,dest/f.name)
    assert any(dest.iterdir())
    components.append(dict(name=n,version=v,license=row['license'],cargo_sha256=h))
sbom=dict(scope='Linux x86_64 Cargo dependency resolution including build and test crates. GPU worker uses a separately provisioned Python environment.',version='1.2.0',commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),binary=info['candidate'],source=sha(p/'source/quartz-source.tar'),models=info['models'],observers=info['observers'],components=components)
(p/'SBOM.json').write_text(json.dumps(sbom,indent=2,sort_keys=True)+'\n')
PY
cp "$t/scripts/smoke12.py" "$p/gpu_smoke.py"
cat > "$p/ROLLBACK.md" <<'EOF'
# Install, verify and roll back

Verify the release files from one empty directory with `sha256sum --check release-assets.sha256` and `sha256sum --check SHA256SUMS`. Unpack each version in its own new directory. Check its `CHECKSUMS.txt` before use. Read docs/production/v1.2.0/README.md for the opt-in 8 ms profile and its limitations.

With an existing QUARTZ Python environment and CUDA available, run the following from the extracted 1.2.0 directory. The smoke test exercises the baseline move and both GPU checkpoint families. It imports the worker from the packaged source tree.

```sh
sha256sum --check --quiet CHECKSUMS.txt
mkdir tree work
tar -xf source/quartz-source.tar -C tree
./bin/mcts_demo --version
"$QUARTZ_PYTHON" -I -B gpu_smoke.py 1.2.0
```

Keep the verified GitHub v1.1.0 archive (SHA-256 bbbc8d3c23bef178aec38dd8262fcf4f50d92cb1f6d4ec6f53caafc012397166) beside this installation. Its client latency target remains unresolved. Do not promise an 8 ms service deadline on rollback. Drain requests and stop the server and worker together. In the extracted 1.1.0 directory repeat the inner checks and tree extraction and run the 1.2.0 smoke script by absolute path with argument 1.1.0. Confirm the binary digest e02c77368e3260c054d512059ca977eff39a137b48fe51d11246dd5a2ee6d819 and both model digests before routing requests there. To return to 1.2.0, drain the old server and repeat the 1.2.0 smoke command from its own directory before switching traffic. The two installations share no persistent TT.
EOF
export LC_ALL=C
(cd "$p"; find . -type f ! -path ./CHECKSUMS.txt -print0|sort -z|xargs -0 sha256sum >CHECKSUMS.txt; sha256sum --quiet -c CHECKSUMS.txt)
cp "$p/SBOM.json" "$w/out"
cp "$p/CHECKSUMS.txt" "$y/C10/"
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner --mode='u+rwX,go+rX,go-w' -cf - -C "$p" . | gzip -n -5 >"$w/out/quartz-release.tar.gz"
(cd "$w/out"; sha256sum quartz-release.tar.gz SBOM.json >SHA256SUMS)
mkdir "$b/release"
cp "$w/out/"* "$b/release/"
(cd "$b/release"; sha256sum -c SHA256SUMS)
./venv/bin/python -B - "$y" "$b/release" <<'PY'
from pathlib import Path
import sys,json,hashlib
y,d=map(Path,sys.argv[1:])
x=json.loads((d/'SBOM.json').read_text())
del x['components']
x.update(api='1.1',artifacts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir()},manifest_sha256=hashlib.sha256((y/'C10/CHECKSUMS.txt').read_bytes()).hexdigest(),install='docs/production/v1.2.0/README.md',approval='pending independent audit')
(y/'C10/rc.json').write_text(json.dumps(x,indent=1))
PY
