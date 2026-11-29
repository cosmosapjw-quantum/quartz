"""Final durability check; writes its receipt outside the committed research tree."""
from publish90 import D,R,B,BASE,BR,git,sha
from pathlib import Path
import json,subprocess,datetime

def main():
 latest=json.loads((B/'LATEST.json').read_text())
 head=git('rev-parse','HEAD');assert latest['stage']=='C10' and latest['head']==head
 assert git('branch','--show-current')==BR and git('ls-remote','origin','refs/heads/'+BR).split()[0]==head
 assert not git('status','--porcelain'),git('status','--porcelain')
 recs=[json.loads(x) for x in (B/'STAGE_RECEIPTS.jsonl').read_text().splitlines()]
 stages=[f'R{i:02d}' for i in range(1,11)]+[f'C{i:02d}' for i in range(1,7)]+['C07F']+[f'C{i:02d}' for i in range(7,11)]
 assert [x['stage'] for x in recs]==stages and len(recs)==21
 parent=BASE
 for x in recs:
  assert x['parent']==parent and x['remote']==x['head'] and git('merge-base',parent,x['head'])==parent
  assert (D/'stages'/f"{x['stage']}.md").is_file();parent=x['head']
 assert parent==head
 bundle=B/latest['bundle'];assert sha(bundle)==latest['sha256'] and bundle.stat().st_size==latest['bytes']
 assert list(B.glob('*.bundle'))==[bundle]
 subprocess.run(['git','-C',str(R),'bundle','verify',str(bundle)],check=True)
 cleaned=[json.loads(x) for x in (B/'CLEANUP.jsonl').read_text().splitlines()]
 assert len(cleaned)==20
 for old,clean,new in zip(recs[:-1],cleaned,recs[1:]):
  assert clean['removed']==old['bundle'] and clean['sha256']==old['sha256'] and clean['superseding']==new['bundle']
  assert not (B/old['bundle']).exists()
 oldB=B.parent/'quartz_origin89_native_backups';old=json.loads((oldB/'LATEST.json').read_text())
 assert old['head']==BASE and sha(oldB/old['bundle'])==old['sha256']
 subprocess.run(['git','-C',str(R),'bundle','verify',str(oldB/old['bundle'])],check=True)
 binary=json.loads((D/'BACKUP_BIN90.json').read_text());assert sha(Path(binary['path']))==binary['sha256']
 raw=[]
 for split in ('SMOKE','TRAIN','CAL','TEST','ARENA','RAPFI_ARENA'):
  lock=json.loads((D/f'{split}_LOCK.json').read_text())
  for x in lock['files']:
   assert sha(D/x['file'])==x['sha256'];raw.append(x['file'])
 assert len(raw)==27
 audit=json.loads((D/'AUDIT90.json').read_text())
 for name,h in audit['sources'].items():assert sha(D/name)==h,(name,h)
 freeze='922e7733c3b5a20f5ef398ba3d50ff4572b82128'
 for name in ('MODEL90.json','policy90.py','fit90.py','RAPFI_PLAN90.json','rapfi90.py'):
  assert subprocess.check_output(['git','-C',str(R),'show',freeze+':'+str((D/name).relative_to(R))])==(D/name).read_bytes()
 out=dict(status='verified',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),head=head,tree=git('rev-parse','HEAD^{tree}'),remote=head,
  stage_receipts=len(recs),superseded_duplicates_removed=len(cleaned),current_bundle=latest,parent89_preserved=old,
  binary_backup=binary,archived_shards_verified=len(raw),clean_worktree=True,model_freeze_preserved=freeze,
  final_artifacts={n:sha(D/n) for n in ('REPORT90.md','NEXT90.md','DRIFT90.md','REVIEW90.md','EXECUTION90.json','AUDIT90.json','RAPFI_AUDIT90.json','close90.py')})
 (B/'FINAL90.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
 T=Path('/home/cosmosapjw/quantum/research/quartz_origin90_occupancy_run_20261130');state=json.loads((T/'STATE90.json').read_text())
 state['stage']='C10';state['status']='completed';state['final_head']=head;state['final_receipt']=str(B/'FINAL90.json')
 for c in state['criteria']:c['status']='verified_in_stated_scope'
 state['events'].append(dict(utc=out['utc'],event='R1-R10 and C1-C10 closed; independent review accepted finite scope; final remote/bundle/raw/freeze checks pass'))
 (T/'STATE90.json').write_text(json.dumps(state,indent=2)+'\n')
 print('FINAL90',json.dumps(out,sort_keys=True),flush=True)
if __name__=='__main__':main()
