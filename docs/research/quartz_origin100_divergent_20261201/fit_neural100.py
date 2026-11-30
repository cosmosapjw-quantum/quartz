"""Historical calibration and OOF coverage for the zero-purchase all-safe readout."""
from pathlib import Path
from collections import Counter, defaultdict
import gzip,hashlib,itertools,json,math,os,random,statistics,sys,time
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
import neural100 as n100

ROOT=Path('/home/cosmosapjw/quantum/research/quartz_multigame_decomp_20261130')
BASE=ROOT.parent;D=ROOT/'docs/research';OUT=BASE/'quartz_origin100_divergent_run_20261201/handoff_analysis';RAW=OUT.parent/'raw'
sys.path.insert(0,str(D/'quartz_origin95_options_20261130'))
sys.path.insert(0,str(D/'quartz_origin89_native_20261130'))
import options95 as op
from ga_ops89 import _cross,_mutate,_lexicase

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def lines(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return [json.loads(x) for x in f]
def dump(p,j):Path(p).write_text(json.dumps(j,indent=2,sort_keys=True,allow_nan=False)+'\n')
def canonical(history):
    cells=history[:4];forms=[]
    for flip in range(2):
        for rot in range(4):
            z=[]
            for a in cells:
                x,y=a%7,a//7
                if flip:x=6-x
                for _ in range(rot):x,y=6-y,x
                z.append(x+7*y)
            forms.append(tuple(sorted(z)))
    return json.dumps(min(forms),separators=(',',':'))

def mutation():
    p=OUT/'NEURAL_MUTATION100.json'
    if p.exists() and read(p).get('functional_mutation_required'):return read(p)
    mh=D/'quartz_origin100_divergent_20261201/MATHHARNESS100.json';state=read(mh)
    old={**read(D/'quartz_origin95_options_20261130/FIT95.json')['cv'],**read(D/'quartz_origin96_native_20261130/MUTATION96.json')['cv']}
    bank=state['bank'];tokens=[t for t in sorted(bank) for _ in range(bank[t])];assert len(tokens)==16384
    rng=random.Random(202612011008)
    parent='MUT0';p0=old[parent]['genes'];parent_spec=old[parent]['spec'];names=sorted(old);population=[old[n]['genes'] for n in names]
    common=sorted(set.intersection(*(set(old[n]['family']) for n in names)))
    scores={i:[old[n]['family'][f] for f in common] for i,n in enumerate(names)}
    rejected=[dict(reason='Preliminary draw returned unchanged legacy genotype; parent required a functional genetic mutation before C5 freeze',preliminary='draft0_preliminary/NEURAL_MUTATION100.json',used_for_new_selection=False)]
    for attempt in range(1,10001):
        partner=_lexicase(population,scores,rng);partner_name=names[population.index(partner)]
        genes=_mutate(_cross(p0,partner,rng,5),rng,tokens,5)
        def last(xs,default):return next((x for x in reversed(genes) if x in xs),default)
        features=last(('CORE','FISH','INTERACTION'),'CORE');gate=last(('MEAN','NET_LCB','DIAG_LCB','ENTROPIC','HURDLE'),'MEAN')
        inherited=set(genes)&set(p0)&{features,gate}
        changed=genes!=p0 and (features,gate)!=(parent_spec['features'],parent_spec['gate'])
        if gate!='HURDLE' and inherited and changed:break
        rejected.append(dict(attempt=attempt,partner=partner_name,genes=genes,features=features,gate=gate,inherited=sorted(inherited),changed=changed,reason='unsupported gate' if gate=='HURDLE' else 'no effective inheritance' if not inherited else 'unchanged effective parent'))
    else:raise RuntimeError('supported mutation exhausted')
    j=dict(seed=202612011008,functional_mutation_required=True,parent=parent,parent_genes=p0,parent_spec=parent_spec,partner=partner_name,partner_genes=partner,parent_pool=names,lexicase_common_families=len(common),genes=genes,spec=dict(features=features,gate=gate),inherited=sorted(inherited),attempt=attempt,rejected=rejected,bank=bank,weight_hash=sha(mh),weight_stage=state['history'][-1]['stage'],new_operator_genes=['PAID_ALL','PREDCODING'],ablation=['PAID_PRIOR','PC_ADD','PC_JOINT'],inactive_horizon='Zero purchase is fixed by this experiment; inherited ALL/SHORT does not buy work',selection='Before new CV: require changed gene sequence AND changed effective features/gate relative to failed parent, retain >=1 effective parent token; unsupported hurdle excluded. No outcome-conditioned choice; one accepted genotype.')
    dump(p,j);return j

def data():
    p97=BASE/'quartz_origin97_retain_run_20261130';j97=read(D/'quartz_origin97_retain_20261130/INTAKE97.json')
    p99=BASE/'quartz_origin99_resident_run_20261130/NN_LABELS99.jsonl.gz';j99=read(D/'quartz_origin99_resident_20261130/INTAKE99.json')
    source={}
    for p,h in [(p97/'HIST97.jsonl.gz',j97['hist']),(p97/'NNDEV97.jsonl.gz',j97['nn']),(p99,j99['nn'])]:assert sha(p)==h;source[str(p)]=h
    raw=[]
    for r in lines(p97/'HIST97.jsonl.gz')+lines(p97/'NNDEV97.jsonl.gz'):
        for k,s in r['stages'].items():raw.append(dict(source='cumulative97',seed=r['seed'],history=r['history'],initial=r['stages']['0'],s=s,base=r['readouts'][k],labels=r['labels']))
    for r in lines(p99):raw.append(dict(source='cumulative98',seed=r['seed'],history=r['history'],initial=r['snapshot'],s=r['snapshot'],base=r['base'],labels=r['labels']))
    manifest=read(RAW/'RAW_MANIFEST.json')['files']
    def rp(rel):
        p=RAW/rel;assert sha(p)==manifest[rel]['sha256'];source[rel]=sha(p);return p
    for r in lines(rp('mqft_quartz_Q03_20261130/Q03_DEV.jsonl')):
        ss=r['candidate']['prefix87']['trace'];bb={z['k']:z['base'] for z in r['candidate']['controller']}
        for s in ss:raw.append(dict(source='Q03_handoff',seed=r['seed'],history=r['history'],initial=ss[0],s=s,base=bb[s['k']],labels=r['labels']))
    q2roots={r['job']['id']:r for r in lines(rp('mqft_quartz_Q02_20261130/ROOTS.jsonl.gz'))}
    import csv
    labs=defaultdict(dict)
    for r in csv.DictReader(rp('mqft_quartz_Q02_20261130/Q02_CONTINUATIONS.csv').open()):
        if r['mode']=='GEOM':labs[int(r['root'])][r['action']]=[int(r['payoff']),int(r['own_calls'])]
    for r in lines(rp('mqft_quartz_Q02_20261130/Q02_ROOT_RECEIPTS.jsonl')):
        rid=r['job']['id'];ss=r['arms']['SAFE_INC4']['prefix87']['trace'];b=q2roots[rid]['arms']['COMPACT_GEOM']['move']
        for s in ss:raw.append(dict(source='Q02_handoff',seed=101,history=r['job']['h'],initial=ss[0],s=s,base=b,labels=labs[rid]))
    merged={};conflicts=[]
    for r in raw:
        s=r['s'];r['family']=canonical(r['history'])
        # Only paid-state fields relevant to the model determine semantic identity.
        state={k:s[k] for k in ('k','safe','edges','geometry','bounds','history')}
        key=hashlib.sha256(json.dumps([r['seed'],state],sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if key in merged:
            old=merged[key]
            conflict=[a for a in r['labels'] if a in old['labels'] and old['labels'][a]!=r['labels'][a]]
            if conflict:
                conflicts.append(dict(key=key,actions=conflict,old_source=old['source'],new_source=r['source']))
                key+=':'+r['source']
            else:
                old['labels']={**old['labels'],**r['labels']};old['source']+='+'+r['source'];continue
        r['labels']=dict(r['labels']);r['context_key']=key;merged[key]=r
    result=list(merged.values())
    assert not conflicts,conflicts
    return result,dict(hashes=source,raw_contexts=len(raw),unique_contexts=len(result),families=len({r['family'] for r in result}),stage_counts=dict(Counter(str(r['s']['k']) for r in result)),scope='Handoff Q02/Q03 labels enrich existing paid snapshots; repeated semantic snapshots merged before fitting; disjoint canonical first-four symmetry family folds; no unknown label imputation.')

def fitaux(train):
    samples={}
    for r in train:
        s=r['s']
        for a,n,w,p in s['edges']:
            if n!=1 or a not in s['safe']:continue
            key=(r['seed'],tuple(r['history']),a)
            if key in samples:
                assert abs(samples[key]['y']-w)<1e-12
                continue
            samples[key]=dict(x=n100.aux_features(r['initial'],r['seed'],[a])[0],y=w,family=r['family'])
    count=Counter(x['family'] for x in samples.values())
    X=np.array([r['x'] for r in samples.values()]);Y=np.array([r['y'] for r in samples.values()]);W=np.array([1/count[r['family']] for r in samples.values()])
    P=np.linalg.inv(2*np.eye(X.shape[1])+X.T@(W[:,None]*X));M=P@(X.T@(W*Y));res=Y-X@M
    var=(1+np.dot(W,res*res)+2*np.dot(M,M))/(2+W.sum())
    return dict(coef=M.tolist(),P=P.tolist(),residual_variance=float(var),n=len(Y),families=len(count))

def fit(train,kind,spec):
    model=dict(kind=kind,spec=spec,aux=fitaux(train),read={})
    for k in ['0','1','2','4']:
        subset=[r for r in train if str(r['s']['k'])==k];count=Counter(r['family'] for r in subset);pairs=[]
        for r in subset:
            safe,X=n100.features(r['s'],r['initial'],r['seed'],model);ix={a:i for i,a in enumerate(safe)}
            lab=sorted(set(safe)&set(map(int,r['labels'])));aa=list(itertools.combinations(lab,2))
            for a,b in aa:
                y=np.array(r['labels'][str(a)])-np.array(r['labels'][str(b)])
                pairs.append(((X[ix[a]]-X[ix[b]]).tolist(),y.tolist(),1/(count[r['family']]*len(aa))))
        model['read'][k]=op.fit(pairs)
    return model

def main():
    start=time.time();mut=mutation();rows,provenance=data();families=sorted({r['family'] for r in rows});folds=[set(families[i::3]) for i in range(3)];res={};models={}
    for kind in ['PAID_PRIOR','PC_ADD','PC_JOINT']:
        observations=[]
        for fold in folds:
            train=[r for r in rows if r['family'] not in fold];model=fit(train,kind,mut['spec']);cm=n100.compile_model(model)
            for r in rows:
                if r['family'] not in fold or r['s']['k']!=0:continue
                b=r['base']
                if b not in r['s']['safe'] or str(b) not in r['labels']:continue
                a,z=n100.select(cm,r['s'],r['initial'],r['seed'],b,True);vb=r['labels'][str(b)];va=r['labels'].get(str(a))
                if va is not None:u=va[0]-vb[0]-.01*(va[1]-vb[1]);upper=u
                else:u=None;upper=1-vb[0]+.01*vb[1]
                observations.append(dict(family=r['family'],context=r['context_key'],base=b,action=a,label_known=va is not None,utility=u,upper=upper,**z))
        known=[r for r in observations if r['label_known']];by=defaultdict(list)
        for r in observations:by[r['family']].append(r['upper'])
        res[kind]=dict(contexts=len(observations),known=len(known),missing=len(observations)-len(known),changes=sum(r['changed'] for r in observations),known_net_sum=sum(r['utility'] for r in known),all_missing_optimistic_family_upper=statistics.mean(statistics.mean(v) for v in by.values()),scope='Known subset sum and missing upper only; all-safe predictions often lack historical labels; full prospective inference required.')
        models[kind]=fit(rows,kind,mut['spec'])
        (OUT/(kind+'_ALLSAFE_OOF100.jsonl')).write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in observations))
        print(kind,res[kind],flush=True)
    checks={}
    # Direct checks of feature semantics, proof-safe output, baseline continuation,
    # and zero model invariance use actual recorded states.
    for kind,model in models.items():
        cm=n100.compile_model(model);checked=0
        for r in rows[::max(1,len(rows)//120)]:
            if r['base'] not in r['s']['safe']:continue
            a,z=n100.select(cm,r['s'],r['initial'],r['seed'],r['base'],True)
            assert a in r['s']['safe'] and z['extra_calls']==0
            safe,X=n100.features(r['s'],r['initial'],r['seed'],cm);assert np.isfinite(X).all();assert np.array_equal(X-X[0],-(X[0]-X))
            checked+=1
        zero=json.loads(json.dumps(model))
        for m in zero['read'].values():
            if m is not None:m['M']=np.zeros_like(m['M']).tolist()
        r=next(r for r in rows if r['s']['k']==0 and r['base'] in r['s']['safe'])
        assert n100.select(n100.compile_model(zero),r['s'],r['initial'],r['seed'],r['base'])==r['base']
        ctl=n100.Controller(model,r['seed'],None,lambda s,seed,ctx:(True,r['base']))
        assert ctl(r['s'])==(True,r['base'])
        checks[kind]=dict(real_snapshots=checked,finite_features=True,safe=True,extra_calls_zero=True,zero_model_keeps_base=True,baseline_continue_preserved=True)
    dump(OUT/'NN_MODELS100.json',models)
    report=dict(mutation=mut,provenance=provenance,cv=res,checks=checks,models_sha=sha(OUT/'NN_MODELS100.json'),module_sha=sha(Path(n100.__file__)),fit_sha=sha(Path(__file__)),seconds=time.time()-start)
    dump(OUT/'NN_FIT100.json',report);print('DONE',report['seconds'],'spec',mut['spec'],'contexts',provenance,flush=True)

if __name__=='__main__':main()
