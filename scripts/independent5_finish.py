"""Strict one-look joint decision. Keep strength, release and training claims closed."""
import sys,json,hashlib,gzip,statistics
from pathlib import Path
t=Path(str(Path.cwd())+'_run')
w=t/'attempt-5/C08'
c=w/'confirm'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
identity=read(c/'identity.json')
assert sha(w/'sample_lock.json')==identity['design'] and sha(c/'inputs.json')==identity['inputs']
for f,h in identity['scripts'].items():assert sha(t/'scripts'/f)==h
lock=read(w/'sample_lock.json')
p=c/'analysis/primary'
a=read(p/'score.json')
audit=read(p/'independent.json')
assert audit['complete'] and audit['blocks']==2*lock['n']
results={}
for model in ('171','174'):
    key=model+'.request.low'
    r=a['groups'][key]
    assert r['n_blocks']==lock['n']
    ci=r['paired_bootstrap']['rtt_ms']['cand']
    results[key]=dict(n=r['n_pairs'],worst=r['cand']['rtt_ms'],by_lane={k:[v['rtt_ms']['p95'],v['search_ms']['p95'],v['sims']['p50']] for k,v in r['cand']['lanes'].items()},interval=ci,pass_p8=ci[1]<=8)
d=next((w/'gates/compat').glob('trial.*'))
gate=read(d/'gate.json')
servers=read(d/'server.json')
arenas=read(d/'arena.json')
assert gate['binary']==read(w/'inputs.json')['candidate']
assert len(arenas['lanes'])==len(servers['lanes'])==9
raw=list(map(json.loads,gzip.open(d/'requests.jsonl.gz')))
moves=[r for r in raw if r['request']['cmd']=='move' and not r['response'].get('error_code')]
assert len(moves)==servers['total_queries']+18
assert all(r['response']['evaluator_sha256']==gate['model'] and r['rtt_ms']>0 for r in moves)
assert all(r['response']['error_code']=='terminal_state' for r in raw if r['response'].get('error_code'))
games=list(map(json.loads,gzip.open(d/'games.jsonl.gz')))
assert len(games)==9 and sum(len(r['reply']['move_times170']) for r in games)==gate['arena_moves']
gt12=sum(x[5]>12000000 for r in games for x in r['reply']['move_times170'])
assert gt12==arenas['hard_budget_8ms_queries_gt_12ms_count']
out=dict(P8=results,P_compat=gate,gate_observations=dict(arena_gt12=gt12,server_queries=servers['total_queries']),independent=audit,
          c08_pass=gate['pass'] and all(v['pass_p8'] for v in results.values()),release=False)
print(json.dumps(out,indent=1))
with (w/'confirmation.json').open('x') as f:json.dump(out,f,indent=1)
