"""Post-publication check; receipt outside repo avoids self-referential hashes."""
from pathlib import Path
import hashlib,json,subprocess
D=Path(__file__).resolve().parent;R=D.parents[2]
B=Path.home()/'Dropbox/personal_projects/quartz_origin91_teacher_backups'
P=B.parent/'quartz_origin90_occupancy_backups'
T=R.parent/'quartz_origin91_teacher_run_20261130'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def git(*a):return subprocess.check_output(['git','-C',str(R),*a],text=True).strip()
rs=[json.loads(x) for x in (B/'STAGE_RECEIPTS.jsonl').read_text().splitlines()]
cs=[json.loads(x) for x in (B/'CLEANUP.jsonl').read_text().splitlines()]
expected=[f'R{i:02}' for i in range(1,11)]+['C01','C02','C03','C04','C05N','C05','C06','C07D','C07F','C07','C08','C09','C10']
assert [x['stage'] for x in rs]==expected and len(cs)==22
assert rs[0]['parent']=='985c85b0ad06840b5ecb58619ee6745fa7568c4c'
for i,r in enumerate(rs):
 assert r['remote']==r['head'] and git('rev-parse',r['head']+'^{tree}')==r['tree']
 if i:
  q=rs[i-1];assert r['parent']==q['head']
  assert cs[i-1]==dict(removed=q['bundle'],sha256=q['sha256'],superseding=r['bundle'])
  assert not (B/q['bundle']).exists()
last=rs[-1];p=B/last['bundle'];assert read(B/'LATEST.json')==last
assert set(B.glob('*.bundle'))=={p} and sha(p)==last['sha256'] and p.stat().st_size==last['bytes']
subprocess.run(['git','-C',str(R),'bundle','verify',str(p)],check=True)
assert git('bundle','list-heads',str(p)).split()[0]==last['head']
assert git('rev-parse','HEAD')==last['head']==git('ls-remote','origin','refs/heads/research/quartz-origin91-teacher-20261130').split()[0]
assert git('status','--porcelain')==''
q=P/'C10-985c85b0ad06.bundle';assert q.stat().st_size==17413223 and sha(q)=='51dea8219e9270c1613e92a536e989688694bc1e2b75383a08a2170b192ad9d1'
assert sha(B/'bin/mcts_demo')==read(D/'BINARY91.json')['binary']==sha(T/'mcts_demo')
n=0
for s in ('SMOKE','HIST','TRAIN','CAL','TEST','ARENA'):
 for x in read(D/(s+'_LOCK.json'))['files']:
  assert sha(D/x['file'])==x['sha256'];n+=1
assert n==31
final=dict(head=last['head'],tree=last['tree'],bundle=last['bundle'],sha256=last['sha256'],bytes=last['bytes'],receipts=len(rs),cleanups=len(cs),archives=n,binary=sha(B/'bin/mcts_demo'),remote_equal=True,clean=True,prior_unique_preserved=True)
(B/'FINAL91.json').write_text(json.dumps(final,indent=2)+'\n')
(T/'STATE91.json').write_text(json.dumps(dict(stage='C10',status='complete',final=final,next='Origin92',policy='COMPACT_GEOM',review='orthogonal deterministic; no independent model'),indent=2)+'\n')
print('FINAL91 VERIFIED',json.dumps(final))
