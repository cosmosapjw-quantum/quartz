#!/usr/bin/env python3
"""Verify published audit checkpoint ancestry, inputs, payload, and latest backup."""
from pathlib import Path
import datetime
import hashlib
import json
import shutil
import subprocess

ROOT=Path('/home/cosmosapjw/quantum/research/quartz_audit104_20261201')
ORIGINAL=ROOT.parent/'quartz_multigame_decomp_20261130'
D=ROOT/'docs/research/quartz_audit104_20261201'
RUN=ROOT.parent/'quartz_audit104_run_20261201'
BACKUP=Path('/home/cosmosapjw/Dropbox/personal_projects/quartz_audit104_backups')
BASE='b5ee773ab90f71bdb8c023a5384a186d46048143'
BR='research/quartz-audit104-20261201'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def git(*a):return subprocess.check_output(['git',*a],cwd=ROOT,text=True).strip()
def main():
    stages=[json.loads(x) for x in (D/'STAGES104.jsonl').read_text().splitlines()]
    pubs=[json.loads(x) for x in (RUN/'PUBLICATION104.jsonl').read_text().splitlines()]
    assert [s['stage'] for s in stages]==[p['stage'] for p in pubs]==['A01','A02','A03','A04']
    head=git('rev-parse','HEAD');tree=git('rev-parse','HEAD^{tree}')
    assert head==pubs[-1]['head']==git('ls-remote','origin','refs/heads/'+BR).split()[0]
    assert not git('status','--porcelain')
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ORIGINAL,text=True).strip()==BASE
    subprocess.run(['git','diff','--quiet','HEAD','--'],cwd=ORIGINAL,check=True)
    prefix=str(D.relative_to(ROOT))+'/'
    changed=git('diff','--name-only',BASE,head).splitlines()
    assert changed and all(p.startswith(prefix) for p in changed)
    refs=0
    for stage,pub in zip(stages,pubs):
        for f,h in stage['evidence'].items():
            b=subprocess.check_output(['git','show',pub['head']+':'+prefix+f],cwd=ROOT)
            assert hashlib.sha256(b).hexdigest()==h
            refs+=1
        assert stage['strength_credit']==0
    source=json.loads((D/'SOURCE104.json').read_text())
    for p,h in source['input_sha256'].items():assert sha(p)==h
    assert sha(D/'MATHHARNESS103_FROZEN.json')==source['strength_weights_sha256']
    manifestfile=BACKUP/'manifests/A04.json'
    assert sha(manifestfile)==pubs[-1]['manifest_sha256']
    manifest=json.loads(manifestfile.read_text())
    for p,h in manifest['files'].items():assert sha(D/p)==h
    bundle=BACKUP/pubs[-1]['bundle']
    assert sha(bundle)==pubs[-1]['bundle_sha256']
    subprocess.run(['git','bundle','verify',str(bundle)],cwd=ROOT,check=True,capture_output=True)
    assert list(BACKUP.glob('*.bundle'))==[bundle]
    verified=json.loads((D/'VERIFICATION104.json').read_text());assert verified['status']=='completed' and verified['exit_code']==0
    check=json.loads((D/'PLAN_CHECK104.json').read_text());assert check['status']=='completed'
    plan=json.loads((D/'NEXT_PLAN104.json').read_text())
    assert plan['policy_sha256']==sha(D/'RESEARCH_ALLOCATION104.json') and plan['weights_sha256']==sha(D/'MATHHARNESS103_FROZEN.json')
    assert plan['status']=='PLAN_GENERATED_NOT_EXECUTED' and plan['strength_credit']==0
    out=dict(status='completed',exit_code=0,time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
      head=head,tree=tree,remote_head=head,base=BASE,source_repo_head_unchanged=True,
      checkpoints=len(stages),historical_stage_evidence_hashes_checked=refs,
      current_payload_files_checked=len(manifest['files']),source_files_unchanged=len(source['input_sha256']),
      changed_paths=changed,bundle=str(bundle),bundle_sha256=sha(bundle),
      removed_verified_duplicates=sum(len(p['removed_verified_duplicates']) for p in pubs),
      strength_weights_unchanged=True,new_games=0,new_strength_credit=0,
      diagnostic_plan_status=plan['status'],backup_scope='local verified cumulative bundle; cloud sync not asserted')
    p=RUN/'FINAL_VERIFICATION104.json';p.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    shutil.copy2(p,BACKUP/p.name)
    print(json.dumps(out,sort_keys=True),flush=True)
    print('FINAL_AUDIT104_RECEIPT_SHA256',sha(p),flush=True)
if __name__=='__main__':main()
