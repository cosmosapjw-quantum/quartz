"""Read-only repository/backup closure checks; final receipt lives outside its own Git tree."""
from paths100 import *
import subprocess,hashlib,shutil
def git(*xs):return subprocess.check_output(['git',*xs],cwd=ROOT)
def main():
 expected=[f'R{i:02}' for i in range(1,11)]+[f'C{i:02}' for i in range(1,11)]
 stages=[json.loads(x) for x in (D/'STAGES100.jsonl').read_text().splitlines()]
 pubs=[json.loads(x) for x in (RUN/'PUBLICATION100.jsonl').read_text().splitlines()]
 assert [x['stage'] for x in stages]==expected==[x['stage'] for x in pubs]
 head=git('rev-parse','HEAD').decode().strip();tree=git('rev-parse','HEAD^{tree}').decode().strip()
 remote=git('ls-remote','origin','refs/heads/'+BR).decode().split()[0]
 assert head==remote==pubs[-1]['head']==pubs[-1]['remote'] and tree==pubs[-1]['tree']
 assert git('branch','--show-current').decode().strip()==BR
 prev=BASE
 for s,p in zip(stages,pubs):
  assert p['head']==p['remote']
  subprocess.run(['git','merge-base','--is-ancestor',prev,p['head']],cwd=ROOT,check=True)
  content=git('show',p['head']+':'+str((D/'MATHHARNESS100.json').relative_to(ROOT)))
  assert hashlib.sha256(content).hexdigest()==s['weights_sha256']
  for f,h in s['evidence'].items():
   b=git('show',p['head']+':'+str((D/f).relative_to(ROOT)));assert hashlib.sha256(b).hexdigest()==h,(s['stage'],f)
  prev=p['head']
 w=read(D/'MATHHARNESS100.json');assert [h['stage'] for h in w['history'][-20:]]==['100:'+s for s in expected]
 assert sum(w['bank'].values())==16384 and len(w['bank'])==12 and all(v>0 for v in w['bank'].values())
 assert len(w['origin100_updates'])==len(set(w['origin100_updates']))==5
 for key in ['ARENA_FREEZE100.json','MULTIFREEZE100.json']:
  for p,h in read(D/key)['files'].items():assert sha(p)==h,p
 for p,h in read(D/'BINARY_NATIVE100.json')['sources'].items():assert sha(ROOT/p)==h,p
 a=read(D/'ARENA_LOCK100.json');m=read(D/'MULTILOCK100.json');assert not m['errors']
 for f in a['files']:assert sha(RUN/f['file'])==f['sha256']
 for f in m['files']:assert sha(f['file'])==f['sha256']
 aa=read(D/'MAIN_ANALYSIS100.json');mm=read(D/'MULTIAUDIT100.json')
 assert a['counts']['games']==528 and mm['total_games']==242
 assert aa['physical_totals']['calls']+mm['total_game_calls']==326446
 p=pubs[-1];bundle=BACKUP/p['bundle'];assert sha(bundle)==p['bundle_sha256']
 subprocess.run(['git','bundle','verify',str(bundle)],cwd=ROOT,check=True,capture_output=True)
 assert sorted(x.name for x in BACKUP.glob('*.bundle'))==[p['bundle']]
 for f,h in p['data_sha256'].items():assert sha(BACKUP/'data'/f)==h,f
 assert sha(RUN/'PUBLICATION100.jsonl')==sha(BACKUP/'PUBLICATION100.jsonl')
 assert sha(RUN/'STATE100.json')==sha(BACKUP/'STATE100.json') and read(RUN/'STATE100.json')['next'] is None
 status=git('status','--porcelain').decode().splitlines();assert set(status)<=set(['?? default.log']),status
 r=dict(status='PASS',head=head,tree=tree,remote=remote,stages=20,stage_evidence_hashes_verified=True,
  bank=w['bank'],mathharness_sha256=sha(D/'MATHHARNESS100.json'),independent_updates=len(w['origin100_updates']),
  bundle=str(bundle),bundle_sha256=p['bundle_sha256'],bundle_prerequisite=BASE,
  retained_stage_bundles=1,removed_ancestor_bundles=sum(len(x['removed_duplicate_ancestors']) for x in pubs),
  verified_backup_data_files=len(p['data_sha256']),worktree=status,game_totals=dict(matches=770,terminal=759,censored=11,moves=9734,physical_calls=326446),
  publication_receipt_sha256=sha(RUN/'PUBLICATION100.jsonl'),
  caveat='Filesystem backup bytes verified; Dropbox cloud synchronization not observed. Incremental bundle requires the recorded base commit/history.')
 write(RUN/'FINAL_VERIFY100.json',r);shutil.copy2(RUN/'FINAL_VERIFY100.json',BACKUP/'FINAL_VERIFY100.json')
 assert sha(RUN/'FINAL_VERIFY100.json')==sha(BACKUP/'FINAL_VERIFY100.json')
 print(json.dumps(r,sort_keys=True))
if __name__=='__main__':main()
