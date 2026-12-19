"""Single-threaded fixed-work replay. Same ordered requests and early terminations across arms."""
import os,sys,json,hashlib,statistics,subprocess,gzip,collections,math
from pathlib import Path
dest,wl,ref,cand=map(Path,sys.argv[1:])
env=dict(os.environ,OMP_NUM_THREADS='1',RAYON_NUM_THREADS='1')
rows=list(map(json.loads,wl.open()))
assert len(rows)==289
groups=collections.defaultdict(list)
for i in range(0,288,2):
    assert rows[i]==dict(cmd='configure_prod',clear_cache=True)
    groups[rows[i+1]['game']].extend(rows[i:i+2])
assert len(groups)==9
summary={}
for lane,qs in groups.items():
    assert len(qs)==32
    stream=''.join(json.dumps(q)+'\n' for q in qs)
    (dest/(lane+'.input')).write_text(stream)
    expected=None
    paired=[]
    for rep in range(4):
        vals={}
        for side,binary in ([('ref',ref),('cand',cand)][::1 if rep%2==0 else -1]):
            stem=dest/f'{lane}.{rep}.{side}'
            r=subprocess.run(['perf','stat','-x,','-e','instructions,task-clock','-o',str(stem)+'.perf',binary,'--server'],input=stream,env=env,text=True,capture_output=True,check=True,timeout=90)
            with gzip.open(str(stem)+'.jsonl.gz','xt') as f:f.write(r.stdout)
            actions=[]
            for q,p in zip(qs,map(json.loads,r.stdout.splitlines()),strict=True):
                if q['cmd']=='configure_prod':
                    assert p['configured'] is True
                    continue
                v=p['visit_probs']
                assert len(dict(v))==len(v) and all(0<=x<=1 for _,x in v) and abs(math.fsum(x for _,x in v)-1)<1e-6
                actions.append([p[k] for k in 'move move_str chosen_idx sims_total blocks root_value visit_probs'.split()])
            if expected is None:expected=actions
            assert actions==expected and len(actions)==16
            vals[side]={v[2]:float(v[0]) for v in (line.split(',') for line in Path(str(stem)+'.perf').read_text().splitlines()) if len(v)>2 and v[2] in ('instructions','task-clock')}
        paired.append({k:vals['cand'][k]/vals['ref'][k] for k in ('instructions','task-clock')})
    summary[lane]={'paired':paired,'median':{k:statistics.median(row[k] for row in paired) for k in paired[0]}}
(dest/'lanes.json').write_text(json.dumps(summary,indent=2))
