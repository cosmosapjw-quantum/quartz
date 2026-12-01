from pathlib import Path
import hashlib,json,subprocess,sys,shutil,datetime
D=Path(__file__).resolve().parent;ROOT=D.parents[2];RUN=ROOT.parent/'quartz_origin105_reply_run_20261201';B=Path.home()/'Dropbox/personal_projects/quartz_origin105_reply_backups'
BASE='a909d483977460ad2da1eb63d2af4f26e75f5a8c';BR='research/quartz-origin105-reply-20261201'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def git(*a):return subprocess.check_output(['git',*a],cwd=ROOT,text=True).strip()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
stage,note,*refs=sys.argv[1:]
assert git('branch','--show-current')==BR
f=D/'STAGES105.jsonl';hist=[json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
assert stage==['P01','P02','P03','P04'][len(hist)]
plan=json.loads((D/'PLAN105.json').read_text())
assert sha(D.parent/'quartz_audit104_20261201/MATHHARNESS103_FROZEN.json')==plan['weights_sha']
for p,h in plan['input_files'].items():assert sha(p)==h,p
with f.open('a') as o:o.write(json.dumps(dict(stage=stage,note=note,evidence={p:sha(D/p) for p in refs},weight_sha=plan['weights_sha'],strength_credit=0,time=datetime.datetime.now(datetime.timezone.utc).isoformat()),sort_keys=True)+'\n')
pub=RUN/'PUBLICATION105.jsonl'
old=[json.loads(l) for l in pub.read_text().splitlines()] if pub.exists() else []
if old:shutil.copy2(pub,D/'PUBLICATION_PREVIOUS105.jsonl')
git('add','--',str(D.relative_to(ROOT)))
for p in ('src/mcts_server/info102.rs','src/mcts_server/k47_nn.rs'):
 if stage!='P01':git('add','--',p)
git('diff','--cached','--check');git('commit','-m',f'research(origin105 {stage}): bounded reply probe')
head=git('rev-parse','HEAD');bundle=B/f'{stage}-{head[:12]}.bundle';git('bundle','create',str(bundle),'HEAD','^'+BASE);subprocess.run(['git','bundle','verify',str(bundle)],cwd=ROOT,check=True,capture_output=True)
data={}
for p in RUN.rglob('*'):
 if not p.is_file() or p.name=='PUBLICATION105.jsonl' or '__pycache__' in p.parts or p.suffix=='.partial':continue
 rel=p.relative_to(RUN);dest=B/'data'/rel;dest.parent.mkdir(parents=True,exist_ok=True);h=sha(p)
 if not dest.exists() or sha(dest)!=h:shutil.copy2(p,dest)
 assert sha(dest)==h;data[str(rel)]=h
man=B/f'MANIFEST-{stage}.json';write(man,dict(stage=stage,head=head,files=data,bundle_sha=sha(bundle)))
git('push','origin','HEAD:refs/heads/'+BR);assert git('ls-remote','origin','refs/heads/'+BR).split()[0]==head
removed=[]
for z in old:
 p=B/z['bundle']
 if p.exists():
  assert sha(p)==z['bundle_sha'];subprocess.run(['git','merge-base','--is-ancestor',z['head'],head],cwd=ROOT,check=True);p.unlink();removed.append(p.name)
rec=dict(stage=stage,head=head,tree=git('rev-parse','HEAD^{tree}'),remote=head,bundle=bundle.name,bundle_sha=sha(bundle),manifest=man.name,manifest_sha=sha(man),files=len(data),removed=removed)
with pub.open('a') as o:o.write(json.dumps(rec,sort_keys=True)+'\n')
shutil.copy2(pub,B/pub.name)
print('PUBLISHED105',json.dumps(rec),flush=True)
