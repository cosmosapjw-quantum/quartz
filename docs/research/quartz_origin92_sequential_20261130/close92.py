"""Final non-self-referential receipt chain check."""
from pathlib import Path
import hashlib,json,subprocess
D=Path(__file__).resolve().parent;R=D.parents[2]
B=Path.home()/'Dropbox/personal_projects/quartz_origin92_sequential_backups'
P=B.parent/'quartz_origin91_teacher_backups'
T=R.parent/'quartz_origin92_sequential_run_20261130'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def git(*a):return subprocess.check_output(['git','-C',str(R),*a],text=True).strip()
rs=[json.loads(x) for x in (B/'STAGE_RECEIPTS.jsonl').read_text().splitlines()];cs=[json.loads(x) for x in (B/'CLEANUP.jsonl').read_text().splitlines()]
expected=read(D/'DAG92.json')['stages'];assert len(rs)==24 and len(cs)==23 and [x['stage'] for x in rs]==expected
assert rs[0]['parent']=='93e8ab05879219661aed4e73953cd3e3fc7a7dd5'
for i,x in enumerate(rs):
 assert x['head']==x['remote'] and git('rev-parse',x['head']+'^{tree}')==x['tree']
 if i:
  y=rs[i-1];assert x['parent']==y['head'] and cs[i-1]==dict(removed=y['bundle'],sha256=y['sha256'],superseding=x['bundle'])
  assert not (B/y['bundle']).exists()
r=rs[-1];p=B/r['bundle'];assert read(B/'LATEST.json')==r and set(B.glob('*.bundle'))=={p} and sha(p)==r['sha256'] and p.stat().st_size==r['bytes']
subprocess.run(['git','-C',str(R),'bundle','verify',str(p)],check=True)
assert git('bundle','list-heads',str(p)).split()[0]==r['head']
assert git('rev-parse','HEAD')==r['head']==git('ls-remote','origin','refs/heads/research/quartz-origin92-sequential-20261130').split()[0]
assert git('status','--porcelain')==''
q=P/'C10-93e8ab058792.bundle';assert q.stat().st_size==12773789 and sha(q)=='995808857b49e265ba177e6e348ce33adb42fed4773071c279db9a1c5da35aea'
bi=read(D/'BINARY92.json');assert sha(P/'bin/mcts_demo')==bi['frozen'] and sha(B/'bin/mcts_native92')==bi['binary']==sha(T/'mcts_native92')
for f,h in bi['source'].items():assert sha(R/f)==h
n=0
for s in ('SMOKE','RETAINED','HIST','TRAIN','CAL','TEST','ARENA'):
 for z in read(D/f'{s}_LOCK.json')['files']:assert sha(D/z['file'])==z['sha256'];n+=1
assert n==37
failed=read(D/'FAILED_CAL_COST92.json')['files'];assert len(failed)==6
for z in failed:assert sha(D/z['file'])==z['sha256']
z=dict(head=r['head'],tree=r['tree'],bundle=r['bundle'],sha256=r['sha256'],bytes=r['bytes'],receipts=len(rs),cleanups=len(cs),archives=n,failed_archives=6,binary=bi['binary'],remote_equal=True,clean=True,prior_unique_preserved=True)
(B/'FINAL92.json').write_text(json.dumps(z,indent=2)+'\n')
(T/'STATE92.json').write_text(json.dumps(dict(stage='C10',status='complete',final=z,next='Origin93',default='COMPACT_GEOM'),indent=2)+'\n')
print('FINAL92 VERIFIED',json.dumps(z))
