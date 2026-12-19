"""Verify all 27 generator inputs, streaming only absent files out of RAW171."""
import json,hashlib,tarfile
from pathlib import Path
dest=Path(str(Path.cwd())+'_run')/'restore171'
dest.mkdir(exist_ok=True)
root=Path('/mnt/extdrive/QuartzResearch/quartz_origin171_backups')
manifest=json.loads((root/'RAW171.json').read_text())
assert manifest['sha256']=='c0be5e698ed44b89758cd83cc84c5d860934e21bc7c6ef537ff616d402bcf7be'
local=Path.cwd().parent/'quartz_origin171_combo_20261213_run'
need={f'rep171_0_{lane}_{arm}.jsonl.gz' for lane in 'tictactoe othello6 othello8 gravity_connect4 hex5 chess gomoku7 gomoku15_omok go9_cn'.split() for arm in ('fixed','signed','alloc')}
def verify(name,data):assert hashlib.sha256(data).hexdigest()==manifest['files'][name],name
for name in sorted(need):
    if (local/name).exists():
        verify(name,(local/name).read_bytes())
        if not (dest/name).exists():(dest/name).symlink_to(local/name)
missing={name for name in need if not (dest/name).exists()}
print('restore',len(missing),flush=True)
if missing:
    with tarfile.open(root/'RAW171.tar.gz','r|gz') as arc:
        for member in arc:
            name=Path(member.name).name
            if member.isfile() and name in missing:
                data=arc.extractfile(member).read()
                verify(name,data)
                with (dest/name).open('xb') as f:f.write(data)
                missing.remove(name)
                if not missing:break
assert not missing
for name in sorted(need):verify(name,(dest/name).read_bytes())
print('verified',len(need))
