from paths103 import *
import weights95 as mh
import subprocess,shutil,datetime
def git(*a):return subprocess.check_output(['git',*a],cwd=ROOT,text=True).strip()
def main():
 stage=sys.argv[1];note=sys.argv[2];refs=sys.argv[3:]
 seq=[f'R{i:02}' for i in range(1,11)]+[f'C{i:02}' for i in range(1,11)]
 lp=D/'STAGES103.jsonl'
 hist=[json.loads(x) for x in lp.read_text().splitlines()] if lp.exists() else []
 assert len(hist)<20 and stage==seq[len(hist)],(stage,len(hist))
 assert git('branch','--show-current')==BR
 assert all((D/f).is_file() for f in refs),refs
 wp=D/'MATHHARNESS103.json'
 if wp.exists():s=read(wp)
 else:
  s=read(P102/'MATHHARNESS102.json')
  assert s['history'][-1]['stage']=='102:C10'
  s['origin103_parent']=sha(P102/'MATHHARNESS102.json');s['origin103_updates']=[]
 mh.TOKENS=tuple(sorted(s['masses']))
 mh.stage(s,'103:'+stage,note);write(wp,s)
 entry=dict(stage=stage,time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),note=note,
  evidence={f:sha(D/f) for f in refs},weights_sha256=sha(wp),branch=BR,base=BASE,
  drift='separate metacontroller; same evaluator within lanes; historical proof masks; actual cost; original P2 unchanged')
 with lp.open('a') as f:f.write(json.dumps(entry,sort_keys=True)+'\n')
 receipt=RUN/'PUBLICATION103.jsonl'
 if receipt.exists():shutil.copy2(receipt,D/'PUBLICATION_PREVIOUS103.jsonl')
 git('add',str(D.relative_to(ROOT)))
 if stage.startswith('C') and (D/'SOURCE_PATHS103.json').exists():
  for p in read(D/'SOURCE_PATHS103.json')['paths']:
   if (ROOT/p).exists():git('add','--',p)
   else:assert stage in ('C01','C02','C03','C04') and read(D/'BASELINE103.json')['source_before'].get(p,'required') is None, p
 git('commit','-m',f'research(origin103 {stage}): parent anchored information and evidence')
 head=git('rev-parse','HEAD');tree=git('rev-parse','HEAD^{tree}')
 bundle=BACKUP/(stage+'-'+head[:12]+'.bundle')
 git('bundle','create',str(bundle),'HEAD','^'+BASE)
 subprocess.run(['git','bundle','verify',str(bundle)],cwd=ROOT,check=True,capture_output=True)
 bsha=sha(bundle);data={};dest=BACKUP/'data';dest.mkdir(exist_ok=True)
 for p in sorted(RUN.rglob('*')):
  if not p.is_file() or p.suffix=='.partial' or '__pycache__' in p.parts or p.name in ('STATE103.json','PUBLICATION103.jsonl'):continue
  # Only completed evidence belongs in a checkpoint; full Rust regression is bound at C08.
  if stage in ('C05','C06','C07') and p.name=='RUST_TEST103.log':continue
  rel=p.relative_to(RUN);q=dest/rel;q.parent.mkdir(parents=True,exist_ok=True);h=sha(p)
  if not q.exists() or sha(q)!=h:shutil.copy2(p,q)
  assert sha(q)==h,(str(p),'changed during backup')
  data[str(rel)]=h
 md=BACKUP/'manifests';md.mkdir(exist_ok=True);manifest=md/(stage+'.json')
 write(manifest,dict(stage=stage,head=head,data_sha256=data))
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
 r=dict(stage=stage,head=head,tree=tree,remote=remote,bundle=bundle.name,bundle_sha256=bsha,bytes=bundle.stat().st_size,
  manifest=str(manifest.relative_to(BACKUP)),manifest_sha256=sha(manifest),data_files=len(data),removed_duplicate_ancestors=removed)
 with receipt.open('a') as f:f.write(json.dumps(r,sort_keys=True)+'\n')
 shutil.copy2(receipt,BACKUP/'PUBLICATION103.jsonl')
 write(RUN/'STATE103.json',dict(stage=stage,head=head,next=seq[len(hist)+1] if len(hist)+1<len(seq) else None,note=note))
 shutil.copy2(RUN/'STATE103.json',BACKUP/'STATE103.json')
 print('CHECKPOINT103',stage,head,tree,'backup',bsha,'files',len(data),'removed',len(removed),flush=True)
if __name__=='__main__':main()
