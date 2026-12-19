"""Replay with the preserved original executable and compare all non-timing fields."""
from pathlib import Path
import hashlib, os, subprocess, sys, json
old,new,staging,out=map(Path,sys.argv[1:])
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def records(p):
    result=list(map(json.loads,p.open()))
    assert len(result)==12
    for row in result:
        for arm in ('B','J','reference'):
            for key in ('thread_cpu_ns','wall_ns'):
                assert row[arm].pop(key)>=0
    return result
assert sha(old)=='67fcc2e11b41a2c4a92986a46d68d992c8aa7791a351b2846a368ddeade17ae9'
result=dict(origin165=sha(old),candidate=sha(new),lanes={})
for lane in ('tictactoe','gravity_connect4','hex5','gomoku7','go9_cn'):
    name=f'legacy-{lane}-mcts_demo165.jsonl'
    files=[staging/name]
    for arm,binary in [('original',old),('candidate',new)]:
        p=out/f'{arm}-{lane}.jsonl'
        with p.open('xb') as f:
            subprocess.run([binary,'--hetero139',lane,'test'],env=dict(os.environ,QUARTZ165_V5_EB='1',OMP_NUM_THREADS='1'),stdout=f,check=True,timeout=120)
        files.append(p)
    a,b,c=map(records,files)
    assert a==b==c,lane
    result['lanes'][lane]=dict(rows=len(a),sha256_staged_original_replay_candidate=list(map(sha,files)),
        staged_origin='v1.0.1 substitute' if lane in ('go9_cn','gomoku7') else 'historical',
        mismatch_class='3 measured time only',excluded=['thread_cpu_ns','wall_ns'],other_diffs=0)
print(json.dumps(result,indent=2))
