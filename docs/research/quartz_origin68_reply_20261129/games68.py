"""Actual same-evaluator B32 continuations and arenas, separate direct NN probe accounting."""
from plan68 import D,T,SEEDS,EXTRA,NOVEL,TRANSFER,ARMS,DEV,sha,read
from eval68 import n,load_eval,from_history,won,FULL,select,allocation
from evidence68 import observe,apply
import json,gzip,sys,collections as C,random,multiprocessing as mp,time
from concurrent.futures import ProcessPoolExecutor
NEW=('OLD','GEOM','REPLY')
def req(s,h,policy,model):
    if policy=='H4':r=s.early(h,4,1)
    elif policy=='FREE':r=select(s,h)
    else:
        assert policy in ('MA4','VOTE',*NEW);r=allocation(s,h,3)
    t=time.perf_counter_ns();c=time.process_time_ns()
    if policy in NEW:
        m,z=apply(s.ev,r,policy,model[policy])
        if z is not None:r['evidence68']=z
    elif policy=='VOTE' and 'allocation65' in r:m=r['allocation65']['fallback']
    else:m=r['move']
    r['cpu_ns']+=time.process_time_ns()-c;r['wall_ns']+=time.perf_counter_ns()-t
    return r,m
def play(s,ev,start,color,policy,model=None,regime=None):
    h=list(start);rr=[];e0=ev.rows
    while True:
        a,b=from_history(h);w=1 if won(a) else -1 if won(b) else 0 if a|b==FULL else None
        if w is not None:break
        side=1-2*(len(h)%2);q=side==color
        if q:r,m=req(s,h,regime if regime is not None and rr else policy,model)
        else:r=s.search(h,False);m=r['move']
        assert r['history']==h and r['move'] not in h and m not in h and 0<=m<49
        r.update(arm='Q' if q else 'B',player=side,ply=len(h),played=m);rr.append(r);h.append(m)
    extra=sum(r.get('evidence68',{}).get('probe_nn',0) for r in rr)
    g=dict(policy=policy,regime=regime,history=h,rows=rr,winner=w,score2=1+color*w,
           actual_nn=sum(r['actual_nn'] for r in rr)+extra,nn=sum(r['nn'] for r in rr)+extra,probe_nn=extra,targets=0,switches=0)
    assert ev.rows-e0==g['actual_nn'];return g
def sem(x):
    if isinstance(x,dict):return {k:sem(v) for k,v in x.items() if not k.endswith('_ns') and k not in ('played','evidence68')}
    if isinstance(x,list):return [sem(v) for v in x]
    return x
def worker(arg):
    mode,seed,i,js=arg;ev=load_eval(seed);path=T/f'{mode}_{seed}_{i}.jsonl.gz';assert not path.exists();ct=C.Counter()
    model=read(D/'MODELS.json') if not mode.startswith('DEV') else None
    def count(g):
        ct['games']+=1;ct['moves']+=len(g['rows']);ct['physical']+=g['actual_nn'];ct['logical']+=g['nn'];ct['probe_nn']+=g['probe_nn']
    with n.NNServer(ev,bin=T/'mcts_demo') as s,gzip.open(path,'wt',compresslevel=3) as f:
        for j in js:
            if mode.startswith('DEV'):
                gs={reg:{arm:play(s,ev,j['history'],j['color'],arm,regime=reg) for arm in j['arm_order']} for reg in j['regime_order']}
                for reg,z in gs.items():
                    for g in z.values():count(g)
                    assert z['MA4']['rows'][0]['played']!=z['VOTE']['rows'][0]['played']
                    assert sem(z['MA4']['rows'][0])==sem(z['VOTE']['rows'][0])
                r=gs['FREE']['MA4']['rows'][0];before=ev.rows;t=time.perf_counter_ns();c=time.process_time_ns()
                obs=observe(ev,r,'REPLY');obs['cpu_ns']=time.process_time_ns()-c;obs['wall_ns']=time.perf_counter_ns()-t
                assert ev.rows-before==obs['probe_nn'];ct['diagnostic_probe_nn']+=obs['probe_nn'];ct['roots']+=1
                f.write(json.dumps(dict(job=j,games=gs,observation=obs),separators=(',',':'),allow_nan=False)+'\n')
            else:
                for color in j['color_order']:
                    gs={}
                    for arm in j['arm_order']:
                        g=play(s,ev,j['opening'],color,arm,model);g.update(job=j,color=color,seed=seed);gs[arm]=g;count(g)
                    f.write(json.dumps(gs,separators=(',',':'),allow_nan=False)+'\n');ct['episodes']+=1
    assert ev.rows==ct['physical']+ct['diagnostic_probe_nn']
    print(mode,'SHARD',seed,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def main(mode):
    p=read(D/'PLAN.json');lock=read(D/'BINARY_LOCK.json');assert sha(T/'mcts_demo')==lock['binary_sha256'];assert lock['plan_sha256']==sha(D/'PLAN.json')
    if mode=='DEV_SMOKE':
        j=p['roots'][0];tasks=[(mode,j['seed'],99,[j])]
    elif mode=='DEV':
        tasks=[]
        for s in SEEDS+EXTRA+NOVEL:
            js=[j for j in p['roots'] if j['seed']==s]
            tasks.extend((mode,s,i,js[i::3]) for i in range(3) if js[i::3])
    else:
        assert mode in ('MAIN','ARCHIVE','NOVEL','TRANSFER','SMOKE')
        panel='MAIN' if mode=='SMOKE' else mode;js=[j for j in p['jobs'] if j['panel']==panel];seeds={'MAIN':SEEDS,'ARCHIVE':EXTRA,'NOVEL':NOVEL,'TRANSFER':TRANSFER}[panel]
        tasks=[(mode,SEEDS[0],0,js[:1])] if mode=='SMOKE' else [(mode,s,i,js[i::3]) for s in seeds for i in range(3) if js[i::3]]
    random.Random(202611296801).shuffle(tasks)
    if len(tasks)==1:fs=[worker(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=p['train_workers'] if mode=='DEV' else p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,tasks))
    ct=C.Counter()
    for m in fs:ct.update(m['counts'])
    expected={'DEV_SMOKE':4,'DEV':3156,'SMOKE':14,'MAIN':2352,'ARCHIVE':504,'NOVEL':504,'TRANSFER':504}[mode];assert ct['games']==expected
    (T/(mode+'_LOCK.json')).write_text(json.dumps(dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN.json'),source=sha(D/'games68.py'),eval_source=sha(D/'eval68.py'),evidence_source=sha(D/'evidence68.py'),binary=lock['binary_sha256'],model=None if mode.startswith('DEV') else sha(D/'MODELS.json')),indent=2,sort_keys=True)+'\n')
    print(mode,dict(ct),flush=True)
if __name__=='__main__':main(sys.argv[1])
