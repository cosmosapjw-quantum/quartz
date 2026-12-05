"""Restore a selected156 stage from its verified code bundle and complete CAS map."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, stat, subprocess, tempfile, time
from common156 import BASE, BACKUP, read, sha, write


def run(*args, cwd):
    return subprocess.check_output(list(args), cwd=cwd, text=True).strip()


def safe(text):
    p = Path(text)
    assert not p.is_absolute() and '..' not in p.parts and str(p) == text
    return p


def restore(stage, backup):
    backup = Path(backup).resolve(strict=True)
    rows = [json.loads(x) for x in (backup/'PUBLICATION156.jsonl').read_text().splitlines()]
    pub = next(x for x in rows if x['stage'] == stage)
    mp = backup/pub['manifest']; assert sha(mp) == pub['manifest_sha']
    m = read(mp); assert m['base'] == BASE
    base = read(backup/'BASE156.json')
    bp = backup/Path(base['path']).name
    assert sha(bp) == base['sha256'] == m['base_bundle_sha256']
    bundle = backup/m['bundle']; assert sha(bundle) == m['bundle_sha']
    seen = set(); historical = []
    for row in rows:
        p = backup/row['manifest']; assert sha(p) == row['manifest_sha']
        x = read(p); historical.append({'stage':row['stage'],'sha256':sha(p)})
        for digest in set(x['data'].values()) - seen:
            assert len(digest) == 64 and all(c in '0123456789abcdef' for c in digest)
            obj = backup/'objects'/digest
            assert obj.is_file() and not obj.is_symlink() and sha(obj) == digest
            seen.add(digest)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='quartz156-restore-') as tmp:
        root = Path(tmp)/'repo'; root.mkdir()
        run('git','init','-q',str(root),cwd=root)
        run('git','bundle','verify',str(bp),cwd=root)
        run('git','fetch','--no-tags',str(bp),base['source_ref'],cwd=root)
        run('git','update-ref','refs/heads/base',BASE,cwd=root)
        run('git','bundle','verify',str(bundle),cwd=root)
        run('git','fetch','--no-tags',str(bundle),'HEAD',cwd=root)
        run('git','checkout','--detach','--force','FETCH_HEAD',cwd=root)
        assert run('git','rev-parse','HEAD',cwd=root) == m['head']
        assert run('git','rev-parse','HEAD^{tree}',cwd=root) == m['tree']
        assert not (root/'.git/objects/info/alternates').exists()
        run('git','fsck','--connectivity-only','--no-reflogs',cwd=root)
        out = Path(tmp)/'quartz_origin156_amortized_memory_run_20261205'
        for name,digest in m['data'].items():
            p = out/safe(name); p.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(backup/'objects'/digest,p)
            meta = m['data_meta'][name]
            assert sha(p) == digest and p.stat().st_size == meta['bytes']
            p.chmod(meta['mode']); assert stat.S_IMODE(p.stat().st_mode) == meta['mode']
        result = {'stage':stage,'head':m['head'],'tree':m['tree'],'status':'code_data_verified',
                  'backup_directory_used':str(backup),'cas_objects_checked':len(seen),
                  'data_paths_restored':len(m['data']),'historical_manifests':historical,
                  'manifest_sha256':sha(mp),'elapsed_s':time.monotonic()-start,
                  'runtime_probe':'not_yet_requested_by_theory_checkpoint'}
    write(backup/('READBACK-'+stage+'.json'),result)
    print(json.dumps(result),flush=True)
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('stage');p.add_argument('--backup-dir',default=str(BACKUP));a=p.parse_args()
    restore(a.stage,a.backup_dir)
