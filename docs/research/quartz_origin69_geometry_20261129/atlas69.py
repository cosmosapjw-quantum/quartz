"""Recompute all safe candidate geometry for historical roots; actual labels unchanged."""
from plan69 import D,T,P,read,sha,raw
from evidence69 import observe,counts,ref_counts
from audit69 import check_observation,coordinate_counts
from collections import Counter
import gzip,json,random,time,statistics
def main():
    p=read(D/'PLAN.json');pl=read(P/'PLAN.json');lock=read(P/'DEV_LOCK.json');assert sha(P/'DEV_LOCK.json')==p['parent_lock_sha256']['DEV']
    ct=Counter();rows=[];bench=[]
    for m in lock['files']:
        f=P/m['file'];assert sha(f)==m['sha256']
        for z in raw(f):
            j=z['job'];assert j==pl['roots'][j['id']]
            r=z['games']['FREE']['MA4']['rows'][0];obs=observe(r,True);fs,cost=check_observation(r,obs,'GEOM',True);assert cost==0
            assert max(abs(x-y) for x,y in zip(fs['GEOM'],z['observation']['features']['GEOM']))<1e-12
            assert max(abs(x-y) for x,y in zip(fs['OLD'],z['observation']['features']['OLD']))<1e-12
            labels={k:g['VOTE']['score2']-g['MA4']['score2'] for k,g in z['games'].items()}
            rows.append(dict(id=j['id'],source='HIST',split='TRAIN',domain=j['domain'],source_opening=j['source_opening'],history=j['history'],labels=labels,features=fs,counts=obs['counts']))
            ct['roots']+=1;ct['candidates']+=len(obs['counts']);bench.append((j['history'],[obs['a'],obs['b']],r['allocation65']['safe']))
    assert sorted(r['id'] for r in rows)==list(range(789))
    with gzip.open(T/'HIST_ATLAS.json.gz','wt',compresslevel=6) as f:json.dump(rows,f,allow_nan=False,separators=(',',':'))
    # Same output conversion for all methods, one process, interleaved randomized order, warmup.
    rng=random.Random(2026112969);bench=rng.sample(bench,64);result={}
    methods={'python':ref_counts,'rust_incremental':counts,'rust_full':lambda h,m:counts(h,m,True)}
    for mode,index in [('pair',1),('all_safe',2)]:
        for h,*ms in bench:
            moves=ms[index-1];y=ref_counts(h,moves)
            assert counts(h,moves)==counts(h,moves,True)==y
        ts={k:[] for k in methods};checksum={k:[] for k in methods}
        for rep in range(5):
            for k in rng.sample(list(methods),len(methods)):
                fn=methods[k];c=time.process_time_ns();s=0
                for _ in range(3):
                    for job in bench:
                        q=fn(job[0],job[index]);s+=sum(sum(x) for x in q.values())
                ts[k].append(time.process_time_ns()-c);checksum[k].append(s)
        assert len({v for xs in checksum.values() for v in xs})==1
        result[mode]=dict(roots=len(bench),calls_per_rep=3*len(bench),candidate_rows_per_rep=3*sum(len(j[index]) for j in bench),
                          ns=ts,median_ns={k:statistics.median(v) for k,v in ts.items()},checksum=checksum)
    out=dict(counts=dict(ct),historical_lock=sha(P/'DEV_LOCK.json'),atlas_sha256=sha(T/'HIST_ATLAS.json.gz'),benchmark=result,scope='CPU process time including Python FFI/output conversion; no arena speed inference')
    (T/'HIST_VERIFY.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(out,flush=True)
if __name__=='__main__':main()
