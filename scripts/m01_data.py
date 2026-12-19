"""Collect CPU block times, keeping D4-equivalent opening sequences together."""
import json, os, random, subprocess, sys
from pathlib import Path
import numpy as np
binary, directory = sys.argv[1:]
root=Path(directory)
rng=random.Random(2026121805)
lanes=dict(tictactoe=3,othello6=6,othello8=8,gravity_connect4=7,hex5=5,chess=8,gomoku7=7,gomoku15_omok=15,go9_cn=9)

def group(lane, moves):
    n=lanes[lane]
    if lane=='chess':
        return min(tuple(moves),tuple(''.join(chr(201-ord(c)) if c in 'abcdefgh' else c for c in m) for m in moves))
    if lane=='gravity_connect4':
        return min(tuple(moves),tuple(n-1-m for m in moves))
    def transform(i,k):
        if i>=n*n: return i
        a,b=divmod(i,n)
        if k>=4:a,b=b,a
        if k&1:a=n-1-a
        if k&2:b=n-1-b
        return a*n+b
    return min(tuple(transform(i,k) for i in moves) for k in range(8))

def server(**env):
    return subprocess.Popen([binary,"--server"],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
        env=dict(os.environ,RAYON_NUM_THREADS="1",OMP_NUM_THREADS="1",**env))
def ask(s,q):
    print(json.dumps(q),file=s.stdin,flush=True)
    r=json.loads(s.stdout.readline())
    if "error" in r: raise ValueError((q,r))
    return r
probe=server(QUARTZ_V12_RULES_PROBE="1")
log=root/"cpu.blocks"
srv=server(QUARTZ_V12_BLOCK_LOG=str(log))
meta=[]
try:
    for lane in lanes:
        seen=set()
        for trial in range(150):
            moves=[]
            for ply in range(4):
                mask=ask(probe,dict(cmd="move",game=lane,moves=moves,diagnostic_legal_only=True))
                index,(_,name)=rng.choice(mask["actions"])
                moves.append(name if lane=="chess" else index)
            key=group(lane,moves)
            if key in seen:continue
            cfg=ask(srv,dict(cmd="configure_prod",clear_cache=True))
            assert cfg["configured"]
            q=dict(cmd="move",game=lane,moves=moves,controller_mode="quartz_prod",virtual_clock_blocks=16,
                   virtual_clock_step_ns=500000,include_visit_probs=True,seed=2026121806+len(seen))
            result=ask(srv,q)
            ok=result["blocks"]>=8
            meta.append(dict(group=key,query=q,result=result,split=(["train","train","val","test"][len(seen)] if ok else None)))
            if ok:seen.add(key)
            if len(seen)==4:break
        assert len(seen)==4,lane
finally:
    for s in [probe,srv]:
        s.stdin.close()
        s.wait(timeout=10)
    (root/'queries.json').write_text(json.dumps(meta))
samples=[];splits=[]
for r,blocks in zip(meta,map(json.loads,log.open()),strict=True):
    if not r['split']:continue
    assert len(blocks)==r['result']['blocks']
    samples.append([x['cost_ns']/1000 for x in blocks[:8]])
    splits.append(r['split'])
assert len(samples)==36
np.savez(root/'cost.npz',block_us=np.array(samples),partition=np.array(splits))
spec=dict(schema="autosim-problem/1",id="quartz_block_cost",description="First eight measured CPU search block costs in microseconds on grouped openings of nine QUARTZ lanes. One observed block, predict seven.",
 fields={"block_us":dict(unit="us",description="elapsed wall time per block")},dt=1,
 windows=dict(input=1,horizon=7,perTrajectory="first"),split=dict(rule="column",key="partition"),
 penalties=dict(dynamics=False,variance=False),goal=dict(question="Does a residual correction improve fixed-work cost forecasts?",hypothesis="Early block cost explains later cost with a multiplicative closure.",criteria=["Lower validation RMSE"]))
(root/'draft.json').write_text(json.dumps(spec))
