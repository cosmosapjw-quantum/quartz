"""Rebuild read-only probe inputs without changing historical staging."""
from pathlib import Path
import hashlib, json, sys, tarfile
src=Path("docs/research/quartz_origin168_switch_20261212/OBSERVATIONS")
manifest=json.load(src.with_suffix(".json").open())
archive=src.with_suffix(".tar.gz")
digest=lambda data:hashlib.sha256(data).hexdigest()
assert digest(archive.read_bytes())==manifest["archive"]
out=Path(sys.argv[1])
out.mkdir(parents=True,exist_ok=True)
with tarfile.open(archive) as t:
 for key,sha in manifest['files'].items():
    if not key.startswith("run/") or not key.endswith(".jsonl.gz"): continue
    path=out/Path(key).name
    data=t.extractfile(key).read()
    assert digest(data)==sha
    if not path.exists():
        with path.open('xb') as f:f.write(data)
    assert digest(path.read_bytes())==sha
    if path.name.startswith('chess_'):print(path.name,sha,len(data))
