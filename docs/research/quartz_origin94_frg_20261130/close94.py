"""Close the cumulative receipt chain without self-referential Git metadata."""
from pathlib import Path
import hashlib,json,subprocess,gzip

D=Path(__file__).resolve().parent
R=D.parents[2]
T=R.parent/'quartz_origin94_frg_run_20261130'
B=Path.home()/'Dropbox/personal_projects/quartz_origin94_frg_backups'
P=B.parent/'quartz_origin93_retain_backups'
BASE='b88f087ec5c432013ddb5bfbf316dea31a96ed14'
BRANCH='research/quartz-origin94-frg-20261130'

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):return json.loads(Path(p).read_text())
def git(*args):return subprocess.check_output(['git','-C',str(R),*args],text=True).strip()

def main():
 receipts=[json.loads(x) for x in (B/'STAGE_RECEIPTS.jsonl').read_text().splitlines()]
 cleanups=[json.loads(x) for x in (B/'CLEANUP.jsonl').read_text().splitlines()]
 stages=[x['stage'] for x in receipts]
 assert stages==read(D/'DAG94.json')['stages']
 assert len(stages)==len(set(stages)) and receipts[0]['parent']==BASE
 assert all(f'{p}{i:02}' in stages for p in ('R','C') for i in range(1,11))
 assert len(cleanups)==len(receipts)-1 and stages[-1]=='C10'
 for i,x in enumerate(receipts):
  assert x['head']==x['remote'] and git('rev-parse',x['head']+'^{tree}')==x['tree']
  if i:
   y=receipts[i-1]
   assert x['parent']==y['head'] and cleanups[i-1]==dict(removed=y['bundle'],sha256=y['sha256'],superseding=x['bundle'])
   assert not (B/y['bundle']).exists()
 last=receipts[-1];bundle=B/last['bundle']
 assert read(B/'LATEST.json')==last and set(B.glob('*.bundle'))=={bundle}
 assert sha(bundle)==last['sha256'] and bundle.stat().st_size==last['bytes']
 subprocess.run(['git','-C',str(R),'bundle','verify',str(bundle)],check=True)
 assert git('bundle','list-heads',str(bundle)).split()[0]==last['head']
 assert git('branch','--show-current')==BRANCH
 assert git('rev-parse','HEAD')==last['head']==git('ls-remote','origin','refs/heads/'+BRANCH).split()[0]
 assert git('status','--porcelain')==''
 prior=P/'C10-b88f087ec5c4.bundle'
 assert prior.stat().st_size==23873128 and sha(prior)=='dff1f22d3e07f72a450cfc05b2664a71b80967e66e75a661dd4f417d510acc8f'
 binary=read(D/'BACKUP_BIN94.json')
 for name in ('new_binary','reused_nn_binary'):
  z=binary[name];p=Path(z['path']);assert sha(p)==z['sha256'] and p.stat().st_size==z['bytes']
 assert sha(T/'mcts_frozen93')==binary['reused_nn_binary']['sha256']
 assert sha(T/'mcts_rapfi94')==binary['new_binary']['sha256']
 for path,h in read(D/'FREEZE94.json')['files'].items():assert sha(R/path)==h,path
 assert sha(D/'CANDIDATES94.json')==read(D/'FREEZE94.json')['candidates']
 freezes=[('C06','CANDIDATES94.json'),('C07F','MODEL94.json'),('C06RF','RAPFI_TRAIN_MODEL94.json'),('C07RF','RAPFI_MODEL94.json')]
 for stage,name in freezes:
  rec=next(x for x in receipts if x['stage']==stage)
  data=subprocess.check_output(['git','-C',str(R),'show',rec['head']+':'+str((D/name).relative_to(R))])
  assert data==(D/name).read_bytes(),name
 rp=read(D/'RAPFI_PLAN94.json')
 assert sha(D/'rapfi94.py')==rp['source']
 assert sha(R/'src/mcts_server/rapfi_k36.rs')==rp['native_source']
 assert sha(rp['bridge'])==rp['bridge_sha256']
 for a in rp['assets']:assert sha(a['path'])==a['sha256']
 for z in read(D/'BASELINE94.json')['models'].values():assert sha(z['path'])==z['sha256']
 names=[]
 for split in ('HIST','TRAIN','CAL','ARENA','RAPFI_TRAIN','RAPFI_CAL','RAPFI_ARENA'):
  assert (D/f'{split}_LOCK.json').read_bytes()==(T/f'{split}_LOCK.json').read_bytes()
  for z in read(D/f'{split}_LOCK.json')['files']:
   assert sha(D/z['file'])==z['sha256']==sha(T/z['file'])
   names.append(z['file'])
 assert len(names)==len(set(names))==30
 assert sha(D/'input/QUARTZ_FRG_THEORY_HANDOFF_20261130.zip')=='646631200349b8f56ee065ebade70b3384db519ca0e00410b4ff4a7c31347b31'
 assert gzip.decompress((D/'RUST_TEST94.log.gz').read_bytes())==(T/'RUST_TEST94.log').read_bytes()
 for x in read(D/'REUSE94.json'):
  if 'ref' in x:
   data=subprocess.check_output(['git','-C',str(R),'show',x['ref']+':'+x['path']])
   assert hashlib.sha256(data).hexdigest()==x['sha256']
 nn=read(D/'AUDIT94.json');ra=read(D/'RAPFI_AUDIT94.json')
 assert ra['status']=='pass_scoped' and ra['auditor']==sha(D/'rapfi_audit94.py')
 assert nn['sources']['audit94.py']==sha(D/'audit94.py')
 assert nn['arenas']['ARENA']['counts']['games']==4608
 assert ra['counts']['checked_rows']==9340 and ra['counts']['nn']==646805
 for path,h in read(D/'ARCHIVE_MANIFEST94.json')['files'].items():assert sha(D/path)==h,path
 z=dict(head=last['head'],tree=last['tree'],bundle=last['bundle'],sha256=last['sha256'],bytes=last['bytes'],receipts=len(receipts),cleanups=len(cleanups),raw_archives=len(names),nn_binary=sha(T/'mcts_frozen93'),rapfi_binary=sha(T/'mcts_rapfi94'),remote_equal=True,clean=True,prior_unique_preserved=True,nn_selected=read(D/'MODEL94.json')['selected'],rapfi_selected=read(D/'RAPFI_MODEL94.json')['selected'],cycle='Origin94',status='complete')
 (B/'FINAL94.json').write_text(json.dumps(z,indent=2)+'\n')
 (T/'STATE94.json').write_text(json.dumps(dict(stage='C10',status='complete',final=z,next='proposed only; no next cycle executed'),indent=2)+'\n')
 print('FINAL94 VERIFIED',json.dumps(z),flush=True)

if __name__=='__main__':main()
