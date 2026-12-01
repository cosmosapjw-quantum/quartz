#!/usr/bin/env python3
"""Publish and verify one bounded audit checkpoint; source inputs stay immutable."""
from pathlib import Path
import datetime
import hashlib
import json
import shutil
import subprocess
import sys

ROOT = Path('/home/cosmosapjw/quantum/research/quartz_audit104_20261201')
ORIGINAL = ROOT.parent / 'quartz_multigame_decomp_20261130'
D = ROOT / 'docs/research/quartz_audit104_20261201'
RUN = ROOT.parent / 'quartz_audit104_run_20261201'
BACKUP = Path('/home/cosmosapjw/Dropbox/personal_projects/quartz_audit104_backups')
BASE = 'b5ee773ab90f71bdb8c023a5384a186d46048143'
BRANCH = 'research/quartz-audit104-20261201'
STAGES = ['A01', 'A02', 'A03', 'A04']

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(p, x):
    Path(p).write_text(json.dumps(x, indent=2, sort_keys=True, ensure_ascii=False) + '\n')

def git(*a):
    return subprocess.check_output(['git', *a], cwd=ROOT, text=True).strip()

def main():
    stage, note, *refs = sys.argv[1:]
    assert git('branch', '--show-current') == BRANCH
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ORIGINAL,text=True).strip() == BASE
    histfile = D / 'STAGES104.jsonl'
    hist = [json.loads(v) for v in histfile.read_text().splitlines()] if histfile.exists() else []
    assert len(hist) < 4 and STAGES[len(hist)] == stage
    source = D / 'SOURCE104.json'
    inputs = json.loads(source.read_text())
    for p, h in inputs['input_sha256'].items():
        assert sha(p) == h, ('source changed', p)
    weights = ORIGINAL / 'docs/research/quartz_origin103_anchor_20261201/MATHHARNESS103.json'
    assert sha(weights) == inputs['strength_weights_sha256']
    assert all((D / f).is_file() for f in refs)
    rec = dict(stage=stage, note=note, time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               evidence={f: sha(D/f) for f in refs}, source_sha256=sha(source),
               strength_credit=0, strength_weights_sha256=sha(weights),
               weight_status='UNCHANGED_REUSED_EVIDENCE; research allocation is separate',
               drift='GM separate controller; same evaluator; original P2/P3 obligations retained')
    with histfile.open('a') as f:
        f.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + '\n')
    receiptfile = RUN / 'PUBLICATION104.jsonl'
    if receiptfile.exists():
        shutil.copy2(receiptfile, D/'PUBLICATION_PREVIOUS104.jsonl')
    git('add', '--', str(D.relative_to(ROOT)))
    staged = git('diff','--cached','--name-only').splitlines()
    assert staged and all(p.startswith(str(D.relative_to(ROOT)) + '/') for p in staged)
    git('commit','-m',f'research(audit104 {stage}): convergence and bottleneck audit')
    head, tree = git('rev-parse','HEAD'), git('rev-parse','HEAD^{tree}')
    bundle = BACKUP / (stage + '-' + head[:12] + '.bundle')
    git('bundle','create',str(bundle),'HEAD','^'+BASE)
    subprocess.run(['git','bundle','verify',str(bundle)],cwd=ROOT,check=True,capture_output=True)
    manifest = dict(stage=stage, head=head, tree=tree, base_required=BASE,
                    bundle=bundle.name,bundle_sha256=sha(bundle),
                    files={str(p.relative_to(D)):sha(p) for p in D.rglob('*')
                           if p.is_file() and '__pycache__' not in p.parts})
    (BACKUP/'manifests').mkdir(exist_ok=True)
    write(BACKUP/'manifests'/f'{stage}.json',manifest)
    git('push','origin','HEAD:refs/heads/'+BRANCH)
    remote = git('ls-remote','origin','refs/heads/'+BRANCH).split()[0]
    assert remote == head
    old = [json.loads(v) for v in receiptfile.read_text().splitlines()] if receiptfile.exists() else []
    removed = []
    for prior in old:
        p = BACKUP/prior['bundle']
        if p.exists():
            assert p.parent == BACKUP and sha(p) == prior['bundle_sha256']
            subprocess.run(['git','merge-base','--is-ancestor',prior['head'],head],cwd=ROOT,check=True)
            p.unlink()
            removed.append(p.name)
    receipt = dict(stage=stage, head=head, tree=tree, remote_head=remote, base_required=BASE,
                   bundle=bundle.name,bundle_sha256=sha(bundle),backup_path=str(BACKUP),
                   payload_files=len(manifest['files']), removed_verified_duplicates=removed,
                   manifest_sha256=sha(BACKUP/'manifests'/f'{stage}.json'))
    with receiptfile.open('a') as f:
        f.write(json.dumps(receipt,sort_keys=True)+'\n')
    shutil.copy2(receiptfile,BACKUP/'PUBLICATION104.jsonl')
    write(RUN/'STATE104.json',dict(stage=stage,head=head,next=STAGES[len(hist)+1] if len(hist)<3 else None))
    shutil.copy2(RUN/'STATE104.json',BACKUP/'STATE104.json')
    print(json.dumps(receipt,sort_keys=True),flush=True)

if __name__ == '__main__':
    main()
