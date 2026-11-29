from pathlib import Path
import json,gzip,hashlib,random,collections as C,shutil
D=Path(__file__).resolve().parent; ROOT=D.parents[2]; T=ROOT.parent/'quartz_origin75_typed_run_20261129'
P=D.parent/'quartz_origin74_robust_20261129'; P58=D.parent/'quartz_kinetic58_stop_20261128'
B=Path.home()/'Dropbox/personal_projects/quartz_origin75_typed_backups'
SEEDS=(101,102,103,105,41,42,43); EXTRA=(211,222,233)
NOVEL=(311,322,333); TRANSFER=(411,422,433); ALL=SEEDS+EXTRA+NOVEL+TRANSFER
ARMS=('FREE','MA4','C0','LEAF','LEAF2','FRONT','CUT','HARD','ADAPT','FRONT0'); DEV=('FREE','MA4')
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def raw(p):
    with gzip.open(p,'rt') as f:yield from map(json.loads,f)
def family(h):
    z=[]
    for t in range(8):
        out=[]
        for a in h:
            r,c=divmod(a,7)
            if t>=4:c=6-c
            for _ in range(t%4):r,c=c,6-r
            out.append(r*7+c)
        z.append(tuple(sorted(out[::2])+sorted(out[1::2])))
    return min(z)
def feature(x,bounds):
    es={e[0]:e[1:] for e in x['edges']};a,b=x['move'],x['rival'];n,w,_=es[a];m,v,_=es[b]
    return 0 if n==0 else 1 if m==0 and w<0 else 2 if m==0 else 3 if v*n>w*m else 4 if w<0 else 5
def targets(x,bounds):
    bd={m:(l,u) for m,l,u in bounds};es={m:(n,w,p) for m,n,w,p in x['edges']}
    a=x['chosen'];safe=x['safe'];ok=[m for m in safe if bd[m][0]!=bd[m][1]]
    def val(m):
        n,w,p=es[m];l,u=bd[m]
        return max(l,min(u,w/n))
    f=[m for m in ok if es[m][0] and m!=a];e=[m for m in ok if not es[m][0] and m!=a]
    out={}
    if f:out['5']=max(f,key=lambda m:(val(m),es[m][0],es[m][2],-m))
    if e:out['6']=max(e,key=lambda m:(es[m][2],-m))
    return out
def make():
    parent=read(P/'PLAN.json');rng=random.Random(2026112975);roots=[];pop={};locks0={};splits={}
    for panel in ('MAIN','ARCHIVE','NOVEL','TRANSFER'):
        lock=read(P/(panel+'_LOCK.json'));assert lock['plan']==sha(P/'PLAN.json');locks0[panel]=sha(P/(panel+'_LOCK.json'))
        js=[j for j in parent['jobs'] if j['panel']==panel];cal=set()
        if panel!='TRANSFER':
            for g in ('central','whole'):
                ids=sorted(j['id'] for j in js if j['geometry']==g)
                cal.update(rng.sample(ids,len(ids)//3))
        splits[panel]=sorted(cal);c=C.Counter()
        seen={}
        for meta in lock['files']:
            f=P/meta['file'];assert sha(f)==meta['sha256']
            for gs in raw(f):
                for arm in ('C0','MIX'):
                    g=gs[arm];j=g['job']
                    for i,r in enumerate(g['rows']):
                        if not r.get('resident72',{}).get('prefix',{}).get('pair_ok') or r['resident72']['op']!=0:continue
                        x=r['allocation65'];bd=r['partial']['bounds'];assert r['arm']=='Q' and r['visits']==4
                        ts=targets(x,bd)
                        if len(ts)!=2:continue
                        aa=x['chosen'];bd0={m:(l,u) for m,l,u in bd};ee={m:n for m,n,w,p in x['edges']}
                        if bd0[aa][0]==bd0[aa][1] or not ee[aa]:continue
                        key=(g['seed'],tuple(r['history']),g['color'])
                        if key in seen:
                            assert seen[key]['snapshot']==x and seen[key]['bounds']==bd
                            continue
                        g0=dict(r['resident72']['prefix']['geometry']);rich=any(g0[m][0] or g0[m][2] or g0[m][3] or g0[m][5] or g0[m][1]>=2 or g0[m][4]>=2 for m in [aa,*ts.values()])
                        seen[key]=dict(rich=bool(rich),domain=panel,family_id=j['id'],seed=g['seed'],color=g['color'],history=r['history'],source_file=meta['file'],source_arm=arm,source_index=i,source_opening=j['opening'],snapshot=x,bounds=bd,root_nn=r['actual_nn'],incumbent=x['chosen'],targets=ts)
        for v in seen.values():
            ts=v['targets'];ms=[v['incumbent'],*ts.values()];assert len(ms)==len(set(ms))
            split='LOCALTEST' if panel=='TRANSFER' else 'CAL' if v['family_id'] in cal else 'TRAIN'
            c[split]+=1
            for k in ts:c['op'+k]+=1
            roots.append(dict(id=len(roots),split=split,**v,force_order=rng.sample(ms,len(ms)),op_order=rng.sample(list(range(1,10)),9),regime_order=rng.sample(list(DEV),2)))
        pop[panel]=dict(c)
    assert len(roots)==487 and sum(len(j['targets']) for j in roots)==974
    assert {k:sum(v.get(x,0) for x in ('TRAIN','CAL','LOCALTEST')) for k,v in pop.items()}=={'MAIN':298,'ARCHIVE':60,'NOVEL':64,'TRANSFER':65}
    prior=set();locks=[];model_hashes=set()
    for p in sorted(D.parent.glob('quartz_*/PLAN.json')):
        if p.parent==D:continue
        x=read(p);js=x.get('jobs',[])
        for v in x.get('models',{}).values() if isinstance(x.get('models'),dict) else []:
            if isinstance(v,dict) and 'sha256' in v:model_hashes.add(v['sha256'])
        if not isinstance(js,list):continue
        valid=[j['opening'] for j in js if isinstance(j,dict) and isinstance(j.get('opening'),list) and len(j['opening'])==4 and all(type(a)==int and 0<=a<49 for a in j['opening'])]
        if valid:prior.update(family(h) for h in valid);locks.append(dict(path=str(p.relative_to(ROOT)),sha256=sha(p),count=len(valid)))
    n=len(prior);jobs=[]
    for panel,N in [('MAIN',12),('ARCHIVE',6),('NOVEL',6),('TRANSFER',6)]:
        for g in ('central','whole'):
            cells=[7*r+c for r in range(1,6) for c in range(1,6)] if g=='central' else list(range(49))
            for _ in range(N):
                while True:
                    op=rng.sample(cells,4);f=family(op)
                    if f not in prior:break
                prior.add(f);jobs.append(dict(id=len(jobs),opening=op,family=f,geometry=g,panel=panel,color_order=rng.sample([1,-1],2),arm_order=rng.sample(list(ARMS),10)))
    assert len(jobs)==60 and len(prior)==n+60
    models=parent['models']
    for ss in ALL:
        m=models[str(ss)];assert sha(m['path'])==m['sha256']
        if ss in EXTRA+NOVEL+TRANSFER:assert sha(m['backup'])==m['sha256']
    binlock=read(P/'BINARY_LOCK.json');binary=ROOT.parent/'quartz_origin74_robust_run_20261129/mcts_demo';assert sha(binary)==binlock['binary_sha256']
    for p,digest in binlock['source_sha256'].items():assert sha(ROOT/p)==digest
    T.mkdir(exist_ok=True)
    pl=dict(jobs=jobs,roots=roots,models=models,parent_lock_sha256=locks0,parent_plan_sha256=sha(P/'PLAN.json'),population=pop,cal_family_ids=splits,prior_families=n,prior_locks=locks,old_binary=str(binary),old_binary_sha256=binlock['binary_sha256'],old_source_sha256=binlock['source_sha256'],workers=6,train_workers=6,seed=2026112975,bootstrap_seed=202611297500,bootstrap_reps=8000,lambda_num=1,lambda_den=500,tau=.1,epistemic=.02,dev_games=2*sum(1+len(j['targets']) for j in roots),dev_requests=9*len(roots))
    (D/'PLAN.json').write_text(json.dumps(pl,indent=2,sort_keys=True)+'\n')
    print('population',pop,'roots',len(roots),'heldout families',len(jobs),'prior',n,'locks',len(locks),'transfer weights',len(TRANSFER))
if __name__=='__main__':make()
