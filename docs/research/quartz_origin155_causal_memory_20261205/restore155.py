"""Backup-only Git/data restore; runtime probes are added with the implemented contract."""
import argparse
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import time
from common155 import sha, read, write


def restore(stage, backup):
    backup = Path(backup).resolve()
    publications = [json.loads(x) for x in (backup / 'PUBLICATION155.jsonl').read_text().splitlines()]
    selected = next(x for x in publications if x['stage'] == stage)
    manifest_path = backup / selected['manifest']
    assert sha(manifest_path) == selected['manifest_sha']
    manifest = read(manifest_path)
    base = read(backup / 'BASE155.json')
    assert sha(backup / 'BASE155.json') == manifest['base_info_sha256']
    assert sha(backup / manifest['base_bundle']) == manifest['base_bundle_sha256'] == base['sha256']
    assert sha(backup / manifest['bundle']) == manifest['bundle_sha'] == selected['bundle_sha']
    start = time.monotonic()
    verified = set()
    historical = []
    for publication in publications[:publications.index(selected) + 1]:
        path = backup / publication['manifest']
        assert sha(path) == publication['manifest_sha']
        old = read(path)
        for digest in set(old['data'].values()):
            if digest not in verified:
                assert sha(backup / 'objects' / digest) == digest
                verified.add(digest)
        historical.append({'stage': publication['stage'], 'manifest_sha256': sha(path)})
    with tempfile.TemporaryDirectory(prefix='quartz155-restore-') as temp:
        temp = Path(temp)
        repo = temp / 'repo'
        run = temp / 'quartz_origin155_causal_memory_run_20261205'
        repo.mkdir(); run.mkdir()
        env = os.environ.copy()
        for key in ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_OBJECT_DIRECTORY', 'GIT_ALTERNATE_OBJECT_DIRECTORIES'):
            env.pop(key, None)
        def git(*args):
            return subprocess.check_output(['git', *args], cwd=repo, env=env, stderr=subprocess.STDOUT, text=True).strip()
        git('init')
        git('fetch', str(backup / manifest['base_bundle']), base['source_ref'] + ':refs/heads/base')
        assert git('rev-parse', 'base') == manifest['base']
        git('bundle', 'verify', str(backup / manifest['bundle']))
        git('fetch', str(backup / manifest['bundle']), 'HEAD:refs/heads/restored')
        git('checkout', 'restored')
        assert git('rev-parse', 'HEAD') == manifest['head']
        assert git('rev-parse', 'HEAD^{tree}') == manifest['tree']
        assert not (repo / '.git/objects/info/alternates').exists()
        git('fsck', '--connectivity-only')
        for name, digest in manifest['data'].items():
            relative = Path(name)
            assert not relative.is_absolute() and '..' not in relative.parts
            destination = run / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(backup / 'objects' / digest, destination)
            metadata = manifest['data_meta'][name]
            os.chmod(destination, metadata['mode'])
            assert destination.stat().st_size == metadata['bytes']
            assert stat.S_IMODE(destination.stat().st_mode) == metadata['mode']
            assert sha(destination) == digest
        document = repo / 'docs/research/quartz_origin155_causal_memory_20261205'
        assert sha(document / 'MATHHARNESS155.json') == selected['mathharness_sha']
        result = {'schema': 'origin155_backup_readback/v1', 'stage': stage,
                  'status': 'git_and_data_verified', 'head': manifest['head'], 'tree': manifest['tree'],
                  'manifest_sha256': sha(manifest_path), 'bundle_sha256': manifest['bundle_sha'],
                  'publication': selected, 'base_bundle_sha256': base['sha256'],
                  'data_paths_restored': len(manifest['data']), 'cas_objects_checked': len(verified),
                  'historical_unique_bytes': sum((backup / 'objects' / digest).stat().st_size for digest in verified),
                  'historical_manifests': historical, 'mathharness_sha256': selected['mathharness_sha'],
                  'isolated_git_without_alternates': True, 'materialized_regular_files_with_modes': True,
                  'runtime_probe': 'not_yet_implemented_at_theory_stage',
                  'not_verified': ['cloud sync', 'whole OS/Python environment restoration'],
                  'elapsed_s': time.monotonic() - start}
    write(backup / ('READBACK-' + stage + '.json'), result)
    print(json.dumps(result, sort_keys=True), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage')
    parser.add_argument('--backup-dir', required=True)
    args = parser.parse_args()
    restore(args.stage, args.backup_dir)
