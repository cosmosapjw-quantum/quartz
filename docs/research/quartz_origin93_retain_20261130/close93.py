"""Final non-self-referential receipt chain and unique backup validation."""
from pathlib import Path
import hashlib,json,subprocess
D=Path(__file__).resolve().parent;R=D.parents[2]
B=Path.home()/'Dropbox/personal_projects/quartz_origin93_retain_backups'
P=B.parent/'quartz_origin92_sequential_backups'
T=R.parent/'quartz_origin93_retain_run_20261130'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def git(*a):return subprocess.check_output(['git','-C',str(R),*a],text=True).strip()
rs=[json.loads(x) for x in (B/'STAGE_RECEIPTS.jsonl').read_text().splitlines()]
cs=[json.loads(x) for x in (B/'CLEANUP.jsonl').read_text().splitlines()]
assert len(rs)==24 and len(cs)==23 and [x['stage'] for x in rs]==read(D/'DAG93.json')['stages']
assert rs[0]['parent']=='6142f43af1b7fa983c7aef98ba708223e698017d'
for i,x in enumerate(rs):
 assert x['head']==x['remote'] and git('rev-parse',x['head']+'^{tree}')==x['tree']
 if i:
  y=rs[i-1];assert x['parent']==y['head'] and cs[i-1]==dict(removed=y['bundle'],sha256=y['sha256'],superseding=x['bundle'])
  assert not (B/y['bundle']).exists()
r=rs[-1];p=B/r['bundle']
assert read(B/'LATEST.json')==r and set(B.glob('*.bundle'))=={p} and sha(p)==r['sha256'] and p.stat().st_size==r['bytes']
subprocess.run(['git','-C',str(R),'bundle','verify',str(p)],check=True)
assert git('bundle','list-heads',str(p)).split()[0]==r['head']
assert git('rev-parse','HEAD')==r['head']==git('ls-remote','origin','refs/heads/research/quartz-origin93-retain-20261130').split()[0]
assert git('status','--porcelain')==''
q=P/'C10-6142f43af1b7.bundle';assert q.stat().st_size==14699187 and sha(q)=='e1930e67634f7c464a09acd4b1cba6b59ffe0604ce203dc351f0064a91d32a08'
bi=read(D/'BINARY93.json');ri=read(D/'RAPFI_BINARY93.json')
assert sha(P/'bin/mcts_native92')==bi['frozen']
for name,h in [('mcts_native93',bi['binary']),('mcts_rapfi93',ri['binary'])]:
 assert sha(B/'bin'/name)==h==sha(T/name)
 assert read(D/'BACKUP_BIN93.json')[name]==dict(bytes=(B/'bin'/name).stat().st_size,sha256=h)
for f,h in bi['source'].items():assert sha(R/f)==h
assert sha(R/'src/mcts_server/rapfi_k36.rs')==ri['source']
n=0
for s in ('HIST','TRAIN','CAL','TEST','ARENA','RAPFI_TRAIN','RAPFI_CAL','RAPFI_ARENA'):
 for z in read(D/f'{s}_LOCK.json')['files']:
  assert sha(D/z['file'])==z['sha256'];n+=1
assert n==36
failed=read(D/'INVALID_CAL93.json')['files'];assert len(failed)==6
for z in failed:assert sha(D/z['file'])==z['sha256']
z=dict(head=r['head'],tree=r['tree'],bundle=r['bundle'],sha256=r['sha256'],bytes=r['bytes'],receipts=len(rs),cleanups=len(cs),archives=n,failed_archives=6,binary=bi['binary'],rapfi_binary=ri['binary'],remote_equal=True,clean=True,prior_unique_preserved=True)
(B/'FINAL93.json').write_text(json.dumps(z,indent=2)+'\n')
(T/'STATE93.json').write_text(json.dumps(dict(stage='C10',status='complete',final=z,next='Origin94',default='COMPACT_GEOM'),indent=2)+'\n')
print('FINAL93 VERIFIED',json.dumps(z))
