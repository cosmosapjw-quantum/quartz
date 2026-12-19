import json,os,subprocess,sys,math,gzip
from pathlib import Path
t=Path(str(Path.cwd())+'_run')
keys='move chosen_idx move_str visit_probs sims_total blocks root_value'.split()
queries=list(map(json.loads,(t/'attempt-1/C05/raw/replay.jsonl').open()))
assert len(queries)==288
with gzip.open(Path(sys.argv[1])/'frames.jsonl.gz','xt') as out:
    for item in queries:
        q=item['request']
        for binary in sys.argv[2:]:
            r=json.loads(subprocess.run([binary,"--server"],input=json.dumps(q)+"\n",capture_output=True,text=True,
                        env={"RAYON_NUM_THREADS":"1","OMP_NUM_THREADS":"1"},timeout=120,check=True).stdout.splitlines()[0])
            print(json.dumps([binary,q,r]),file=out)
            v=r['visit_probs']
            assert v and len(v)==len(dict(v)) and abs(math.fsum(p for _,p in v)-1)<1e-6 and all(p>=0 for _,p in v)
            assert all(r[k]==item['response'][k] for k in keys)
