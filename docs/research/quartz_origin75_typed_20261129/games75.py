from plan75 import D,T,P,SEEDS,EXTRA,NOVEL,TRANSFER,ALL,ARMS,DEV,sha,read
from eval75 import Resident,load_eval,from_history,won,FULL,select,allocation,apply69
from typed75 import POLICIES,decide,readout
import json,gzip,sys,collections as C,random,multiprocessing as mp,time
from concurrent.futures import ProcessPoolExecutor
def req(s,h,policy,model):
    if policy=='H4':r=s.early(h,4,1)
    elif policy=='FREE':r=select(s,h)
    elif policy in ('MA4','G68'):r=allocation(s,h,3)
    else:
        assert policy in POLICIES
        r,choice=s.resident(h,lambda p:decide(p,model,policy))
        if choice is None:return r,r['move']
        t=time.perf_counter_ns();c=time.process_time_ns()
        m,z=readout(r['resident75']['prefix'],choice,r,model);r['gvoc75']=dict(decision=choice,observation=z,chosen=m)
        r['cpu_ns']+=time.process_time_ns()-c;r['wall_ns']+=time.perf_counter_ns()-t
        return r,m
    m=r['move']
    if policy=='G68':
        t=time.perf_counter_ns();c=time.process_time_ns()
        m,z=apply69(r,'G68',model['G68'])
        if z is not None:r['evidence69']=z
        r['cpu_ns']+=time.process_time_ns()-c;r['wall_ns']+=time.perf_counter_ns()-t
    return r,m
def play(s,ev,start,color,policy,model=None,regime=None,force=None):
    h=list(start);rr=[];e0=ev.rows
    while True:
        a,b=from_history(h);w=1 if won(a) else -1 if won(b) else 0 if a|b==FULL else None
        if w is not None:break
        side=1-2*(len(h)%2);q=side==color
        if q:r,m=req(s,h,regime if regime is not None and rr else policy,model)
        else:r=s.search(h,False);m=r['move']
        if not rr and force is not None:assert q and force in r['allocation65']['safe'];m=force
        assert r['history']==h and r['move'] not in h and m not in h and 0<=m<49
        r.update(arm='Q' if q else 'B',player=side,ply=len(h),played=m);rr.append(r);h.append(m)
    g=dict(policy=policy,regime=regime,force=force,history=h,rows=rr,winner=w,score2=1+color*w,actual_nn=sum(r['actual_nn'] for r in rr),nn=sum(r['nn'] for r in rr),targets=0,switches=0)
    assert ev.rows-e0==g['actual_nn'];return g
def sem(x):
    if isinstance(x,dict):return {k:sem(v) for k,v in x.items() if not k.endswith('_ns') and k not in ('played',)}
    if isinstance(x,list):return [sem(v) for v in x]
    return x
def worker(arg):
    mode,seed,i,js=arg;ev=load_eval(seed);path=T/f'{mode}_{seed}_{i}.jsonl.gz';assert not path.exists();ct=C.Counter()
    model=read(D/'MODEL.json') if not mode.startswith('DEV') else None
    def count(g):
        ct['games']+=1;ct['moves']+=len(g['rows']);ct['physical']+=g['actual_nn'];ct['logical']+=g['nn']
    with Resident(ev,bin=T/'mcts_demo') as s,gzip.open(path,'wt',compresslevel=3) as f:
        for j in js:
            if mode.startswith('DEV'):
                gs={reg:{str(m):play(s,ev,j['history'],j['color'],'MA4',regime=reg,force=m) for m in j['force_order']} for reg in j['regime_order']}
                for reg,v in gs.items():
                    for g in v.values():count(g)
                first=gs['FREE'][str(j['incumbent'])]['rows'][0]
                for v in gs.values():
                    for g in v.values():assert sem(g['rows'][0])==sem(first)
                ops={}
                for op0 in j['op_order']:
                    op=int(op0);r,x=s.resident(j['history'],lambda p:dict(op=op));assert x==dict(op=op)
                    pr=r['resident75']['prefix'];assert pr['edges']==j['snapshot']['edges'] and pr['bounds']==j['bounds'] and pr['incumbent']==j['incumbent'] and dict(pr['targets'])=={int(k):v for k,v in j['targets'].items()}
                    ms=[j['incumbent'],j['targets']['5'],j['targets']['6']];assert r['resident75']['schedule']==([ms[(op-1)%3]]*(1 if op<=3 else 2) if op<=6 else []) and pr['pair_ok']
                    ops[op0]=r;ct['requests']+=1;ct['diagnostic_physical']+=r['actual_nn'];ct['diagnostic_logical']+=r['nn'];ct['extra_physical']+=r['actual_nn']-pr['physical']
                ct['roots']+=1
                f.write(json.dumps(dict(job=j,games=gs,operations=ops),separators=(',',':'),allow_nan=False)+'\n')
            else:
                for color in j['color_order']:
                    gs={}
                    for arm in j['arm_order']:
                        g=play(s,ev,j['opening'],color,arm,model);g.update(job=j,color=color,seed=seed);gs[arm]=g;count(g)
                    f.write(json.dumps(gs,separators=(',',':'),allow_nan=False)+'\n');ct['episodes']+=1
    assert ev.rows==ct['physical']+ct['diagnostic_physical']
    print(mode,'SHARD',seed,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def main(mode):
    p=read(D/'PLAN.json');lock=read(D/'BINARY_LOCK.json');assert sha(T/'mcts_demo')==lock['binary_sha256'];assert lock['plan_sha256']==sha(D/'PLAN.json')
    if mode=='DEV_SMOKE':
        j=next(j for j in p['roots'] if len(j['targets'])==2);tasks=[(mode,j['seed'],99,[j])]
    elif mode=='DEV':
        tasks=[]
        for s in ALL:
            js=[j for j in p['roots'] if j['seed']==s]
            tasks.extend((mode,s,i,js[i::3]) for i in range(3) if js[i::3])
    else:
        assert mode in ('MAIN','ARCHIVE','NOVEL','TRANSFER','SMOKE')
        panel='MAIN' if mode=='SMOKE' else mode;js=[j for j in p['jobs'] if j['panel']==panel];seeds={'MAIN':SEEDS,'ARCHIVE':EXTRA,'NOVEL':NOVEL,'TRANSFER':TRANSFER}[panel]
        tasks=[(mode,SEEDS[0],0,js[:1])] if mode=='SMOKE' else [(mode,s,i,js[i::3]) for s in seeds for i in range(3) if js[i::3]]
    random.Random(202611297501).shuffle(tasks)
    if len(tasks)==1:fs=[worker(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=p['train_workers'] if mode=='DEV' else p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,tasks))
    ct=C.Counter()
    for m in fs:ct.update(m['counts'])
    expected={'DEV_SMOKE':6,'DEV':p['dev_games'],'SMOKE':20,'MAIN':3360,'ARCHIVE':720,'NOVEL':720,'TRANSFER':720}[mode];assert ct['games']==expected
    if mode=='DEV':assert ct['requests']==p['dev_requests'] and ct['roots']==487
    (T/(mode+'_LOCK.json')).write_text(json.dumps(dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN.json'),source=sha(D/'games75.py'),eval_source=sha(D/'eval75.py'),gvoc_source=sha(D/'typed75.py'),binary=lock['binary_sha256'],model=None if mode.startswith('DEV') else sha(D/'MODEL.json')),indent=2,sort_keys=True)+'\n')
    print(mode,dict(ct),flush=True)
if __name__=='__main__':main(sys.argv[1])
