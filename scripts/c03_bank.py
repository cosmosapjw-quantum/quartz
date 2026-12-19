"""Partition legal move lists before measuring, reserving distinct schedules for each role."""
from pathlib import Path
import subprocess,os,sys,gzip,json,random,collections,hashlib
from c03_openings import identity,check_splits
t=Path(str(Path.cwd())+'_run')
dest=t/'attempt-5/C03'
prior=t/'attempt-2/C07/raw'
excluded=set()
for path in prior.glob('gpu*/trial.*/pairs.jsonl.gz'):
 for a in map(json.loads,gzip.open(path)):
    excluded.add(identity(a['lane'],a['request']['moves']))
for path in prior.glob('*.jsonl.gz'):
 for _,q,_,_ in map(json.loads,gzip.open(path)):
    if 'moves' in q:excluded.add(identity(q['game'],q['moves']))
for item in json.loads((t/'attempt-1/M01/raw/queries.json').read_text()):
 q=item['query']
 excluded.add(identity(q['game'],q['moves']))
for path in (t/'attempt-1/M03/raw').glob('arms*/trial.*/requests.jsonl'):
 for a in map(json.loads,path.open()):excluded.add(identity(a['lane'],a['request']['moves']))
for path in (t/'attempt-1/C05/raw/replay.jsonl',):
 for a in map(json.loads,path.open()):
    q=a['request']
    excluded.add(identity(q['game'],q['moves']))
for folder in ['attempt-3/C08/raw','attempt-4/C08/raw','attempt-4/C08/confirm/raw','attempt-4/M03/raw']:
 for path in (t/folder).glob('*/trial.*/20*.jsonl.gz'):
    for a in map(json.loads,gzip.open(path)):excluded.add(identity(a['lane'],a['opening']['moves']))
s=subprocess.Popen([t/'bins/clean-v12','--server'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=dict(os.environ,QUARTZ_V12_RULES_PROBE='1',RAYON_NUM_THREADS='1'))
def legal(lane,moves):
 print(json.dumps(dict(cmd='move',game=lane,moves=moves,diagnostic_legal_only=True)),file=s.stdin,flush=True)
 r=json.loads(s.stdout.readline())
 if r.get('error_code')=='terminal_state':return []
 return [name if lane=='chess' else idx for idx,(_,name) in r['actions']]
lanes='tictactoe othello6 othello8 gravity_connect4 hex5 chess gomoku7 gomoku15_omok go9_cn'.split()
roles={'exploration':[],'confirmation':[]}
manifest={}
try:
 for lane in lanes:
    depth=3 if lane=='tictactoe' else 4
    sets={}
    for role,seed in [('exploration',2026121509),('confirmation',2026121555)]:
        rng=random.Random(f'{seed}.{lane}')
        pool={}
        for attempt in range(3000):
            moves=[]
            for i in range(depth):
                options=legal(lane,moves)
                if not options:break
                moves.append(rng.choice(options))
            if len(moves)!=depth or not legal(lane,moves):continue
            k=identity(lane,moves)
            if k in excluded or k in pool:continue
            if (int(k,16)%2==0)!=(role=='exploration'):continue
            pool[k]=moves
            if len(pool)==220:break
        assert len(pool)>=10,(lane,len(pool))
        roles[role].extend((lane,m) for m in pool.values())
        sets[role]=pool
    manifest[lane]=sets
    print(lane,*[len(v) for v in sets.values()],flush=True)
finally:s.stdin.close();s.wait(timeout=10)
n=check_splits(roles)
assert n==sum(len(v) for v in roles.values())
raw=dest/'raw/bank.json'
raw.write_text(json.dumps(manifest))
(dest/'schema.json').write_text(json.dumps(dict(distinct=n,prior_excluded=len(excluded),bank_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),lanes={l:{k:len(v) for k,v in g.items()} for l,g in manifest.items()},method='Legal continuations to ply 3 tictactoe and ply 4 otherwise. Same side to move as old opening depth. Disjoint SHA parity partitions with independent generation seeds. No clock or outcome data. Repeated openings cluster within roles. Exclude all future training games overlapping evaluation states modulo symmetry. Original compatibility fixtures remain conformance tests only.'),indent=1))
