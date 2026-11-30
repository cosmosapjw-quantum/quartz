from paths100 import *
import weights95 as mh
import subprocess,shutil,datetime
def git(*a):return subprocess.check_output(['git',*a],cwd=ROOT,text=True).strip()
def main():
 stage=sys.argv[1];note=sys.argv[2];refs=sys.argv[3:]
 seq=[f'R{i:02}' for i in range(1,11)]+[f'C{i:02}' for i in range(1,11)]
 lp=D/'STAGES100.jsonl'
 hist=[json.loads(x) for x in lp.read_text().splitlines()] if lp.exists() else []
 assert stage==seq[len(hist)],(stage,len(hist))
 assert git('branch','--show-current')==BR
 assert all((D/f).is_file() for f in refs),refs
 wp=D/'MATHHARNESS100.json'
 if wp.exists():s=read(wp)
 else:
  s=read(P99/'MATHHARNESS99.json')
  assert s['history'][-1]['stage']=='99:C10'
  s['origin100_parent']=sha(P99/'MATHHARNESS99.json');s['origin100_updates']=[]
 mh.TOKENS=tuple(sorted(s['masses'])) # Include newly evidenced mutation operators in every later stage bank.
 mh.stage(s,'100:'+stage,note);write(wp,s)
 entry=dict(stage=stage,time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),note=note,
  evidence={f:sha(D/f) for f in refs},weights_sha256=sha(wp),
  drift='separate root metacontroller; same evaluator within lanes; proof masks; physical costs; original P2 unchanged',
  branch=BR,base=BASE)
 with lp.open('a') as f:f.write(json.dumps(entry,sort_keys=True)+'\n')
 receipt=RUN/'PUBLICATION100.jsonl'
 if receipt.exists():shutil.copy2(receipt,D/'PUBLICATION_PREVIOUS100.jsonl')
 git('add',str(D.relative_to(ROOT)))
 if stage.startswith('C'):
  for p in ['src/mcts/four_axis.rs','src/mcts_server/rapfi_k36.rs','src/bin/quartz_multigame_decomp.rs']:
   git('add',p)
 git('commit','-m',f'research(origin100 {stage}): divergent evidence and metacontrol')
 head=git('rev-parse','HEAD');tree=git('rev-parse','HEAD^{tree}')
 backup=BACKUP/(stage+'-'+head[:12]+'.bundle')
 git('bundle','create',str(backup),'HEAD','^'+BASE)
 subprocess.run(['git','bundle','verify',str(backup)],cwd=ROOT,check=True,capture_output=True)
 bsha=sha(backup);data={}
 dest=BACKUP/'data';dest.mkdir(exist_ok=True)
 paths=list(RUN.glob('*'))
 for sub in ['handoff_analysis','evidence','audit100','timing100','smoke100','multi_preflight_revisions','CI100_logs']+[p.name for p in RUN.glob('scratch100_*') if p.is_dir()]:
  if (RUN/sub).exists():paths+=list((RUN/sub).rglob('*'))
 for p in paths:
  if not p.is_file() or p.suffix=='.partial':continue
  rel=p.relative_to(RUN);q=dest/rel;q.parent.mkdir(parents=True,exist_ok=True)
  h=sha(p)
  if not q.exists() or sha(q)!=h:shutil.copy2(p,q)
  assert sha(q)==h
  data[str(rel)]=h
 git('push','origin','HEAD:refs/heads/'+BR)
 remote=git('ls-remote','origin','refs/heads/'+BR).split()[0];assert remote==head
 old=[json.loads(x) for x in receipt.read_text().splitlines()] if receipt.exists() else []
 removed=[]
 for r in old:
  q=BACKUP/r['bundle']
  if q.exists():
   assert sha(q)==r['bundle_sha256']
   subprocess.run(['git','merge-base','--is-ancestor',r['head'],head],cwd=ROOT,check=True)
   q.unlink();removed.append(q.name)
 r=dict(stage=stage,head=head,tree=tree,remote=remote,bundle=backup.name,bundle_sha256=bsha,bytes=backup.stat().st_size,
  data_sha256=data,removed_duplicate_ancestors=removed)
 with receipt.open('a') as f:f.write(json.dumps(r,sort_keys=True)+'\n')
 shutil.copy2(receipt,BACKUP/'PUBLICATION100.jsonl')
 write(RUN/'STATE100.json',dict(stage=stage,head=head,next=seq[len(hist)+1] if len(hist)+1<len(seq) else None,note=note))
 shutil.copy2(RUN/'STATE100.json',BACKUP/'STATE100.json')
 print('CHECKPOINT100',stage,head,tree,'backup',bsha,'files',len(data),'removed',len(removed),flush=True)
if __name__=='__main__':main()
