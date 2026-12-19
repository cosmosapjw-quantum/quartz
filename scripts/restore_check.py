"""Verify raw recovery and both published branch tips from external storage without modifying the checkouts."""
import hashlib,subprocess,tempfile,json,sys,zipfile,os
from pathlib import Path
b=Path(sys.argv[1])
e=Path(sys.argv[2])
def git(*args):return subprocess.check_output(['git',*args],text=True,stderr=subprocess.PIPE).strip()
def sha(f):return hashlib.file_digest(f,'sha256').hexdigest()
ledger=json.loads((e/'journal/ledger.jsonl').read_text().splitlines()[-1])
for file,k in [('research.bundle','research_bundle_sha256'),('evidence.bundle','evidence_bundle_sha256'),('latest.zip','latest_zip_sha256')]:
    with (b/file).open('rb') as f:assert sha(f)==ledger['backup'][k]
with tempfile.TemporaryDirectory(dir='/dev/shm') as td:
    path=Path(td)
    git('init','-q','--bare',td)
    obj=Path(git('rev-parse','--git-common-dir')).resolve()/'objects'
    (path/'objects/info/alternates').write_text(str(obj)+'\n')
    for name in ['research','evidence']:
        bundle=b/(name+'.bundle')
        git('-C',td,'bundle','verify',str(bundle))
        head,branch=git('bundle','list-heads',str(bundle)).split()
        assert head==ledger[name+'_commit']
        git('-C',td,'fetch','--quiet','--no-tags',str(bundle),branch+':refs/heads/'+name)
        assert git('-C',td,'rev-parse',name)==head
    assert git('-C',td,'rev-parse','research^{tree}')==git('rev-parse','HEAD^{tree}')
    prefix=f"attempt-{ledger['attempt']}/{ledger['node']}/"
    manifest=git('-C',td,'show','evidence:runs/v12conv/'+prefix+'raw_manifest.sha256')
    with zipfile.ZipFile(b/'latest.zip') as archive:
        assert archive.testzip() is None
        arrays={name:h for h,name in (line.split('  ',1) for line in archive.read('arrays.sha256').decode().splitlines())}
        total=0
        for line in manifest.splitlines():
            digest,name=line.split('  ',1)
            rel=prefix+name.removeprefix('./')
            with ((b/'arrays'/(arrays[rel]+'.npz')).open('rb') if rel in arrays else archive.open(rel)) as f:
                assert sha(f)==digest,rel
            total+=1
        print(json.dumps(dict(node=ledger['node'],rows=total,zip_members=len(archive.namelist()),research=ledger['research_commit'],evidence=ledger['evidence_commit'],shared_prerequisite='v1.1.0',all_verified=True)))
