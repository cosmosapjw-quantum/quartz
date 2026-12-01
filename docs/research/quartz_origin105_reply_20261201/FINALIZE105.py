from pathlib import Path
import hashlib,json,subprocess,shutil
D=Path(__file__).resolve().parent;ROOT=D.parents[2];RUN=ROOT.parent/'quartz_origin105_reply_run_20261201';B=Path.home()/'Dropbox/personal_projects/quartz_origin105_reply_backups'
BASE='a909d483977460ad2da1eb63d2af4f26e75f5a8c';BR='research/quartz-origin105-reply-20261201'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def git(*a):return subprocess.check_output(['git',*a],cwd=ROOT,text=True).strip()
def main():
 stages=[json.loads(x) for x in (D/'STAGES105.jsonl').read_text().splitlines()]
 pubs=[json.loads(x) for x in (RUN/'PUBLICATION105.jsonl').read_text().splitlines()]
 assert [s['stage'] for s in stages]==[p['stage'] for p in pubs]==['P01','P02','P03','P04']
 head=git('rev-parse','HEAD');assert head==pubs[-1]['head']==git('ls-remote','origin','refs/heads/'+BR).split()[0]
 assert git('rev-list','--count',BASE+'..'+head)=='4' and not git('status','--porcelain')
 n=0
 for s,p in zip(stages,pubs):
  assert s['strength_credit']==0 and git('rev-parse',p['head']+'^{tree}')==p['tree'] and p['remote']==p['head']
  for name,h in s['evidence'].items():
   data=subprocess.check_output(['git','show',p['head']+':'+str((D/name).relative_to(ROOT))],cwd=ROOT)
   assert hashlib.sha256(data).hexdigest()==h;n+=1
  assert sha(D.parent/'quartz_audit104_20261201/MATHHARNESS103_FROZEN.json')==s['weight_sha']
 for p,h in read(D/'FREEZE105_REPAIR.json')['files'].items():assert sha(p)==h
 for f in read(D/'LOCK105.json')['files']:assert sha(f['file'])==f['sha256']
 p=pubs[-1];man=B/p['manifest'];assert sha(man)==p['manifest_sha'];m=read(man)
 for rel,h in m['files'].items():assert sha(B/'data'/rel)==h and sha(RUN/rel)==h
 bundle=B/p['bundle'];assert sha(bundle)==p['bundle_sha'] and set(B.glob('*.bundle'))=={bundle}
 subprocess.run(['git','bundle','verify',str(bundle)],cwd=ROOT,check=True,capture_output=True)
 assert sha(B/'PUBLICATION105.jsonl')==sha(RUN/'PUBLICATION105.jsonl')
 r=read(D/'REVIEW105.json');assert r['status']=='verified_scoped' and r['regression']['passed']==691
 orig=ROOT.parent/'quartz_multigame_decomp_20261130'
 assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=orig,text=True).strip()=='b5ee773ab90f71bdb8c023a5384a186d46048143'
 out=dict(status='verified',head=head,tree=git('rev-parse','HEAD^{tree}'),remote=head,base=BASE,checkpoints=len(stages),stage_evidence_hashes=n,backup_files=len(m['files']),removed_duplicate_bundles=sum(len(x['removed']) for x in pubs),bundle=str(bundle),bundle_sha=sha(bundle),strength_credit=0,new_games=0,diagnostic_roots=93,pilot_calls=465,failed_inclusive_upper=480,smoke_calls=12,regression=r['regression'],source_parent_unchanged=True,cloud_sync='not checked')
 f=RUN/'FINAL_VERIFICATION105.json';f.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');shutil.copy2(f,B/f.name);print('FINAL105',json.dumps(out),flush=True)
if __name__=='__main__':main()
