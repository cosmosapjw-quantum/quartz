"""FRG models consuming immutable ZIP contracts and actual paired history.
Family-blocked development CV chooses mutation parents. Fresh whole-game CAL
and ARENA (parent runner) are the policy-selection and evaluation boundaries.
"""
from paths94 import *
from policy94 import *
from policy83 import fit as jointfit
from ga_ops89 import _lexicase,_cross,_mutate
from collect93 import locked as oldlocked
import collections as C,json,random,math,hashlib,statistics,zipfile
BASE=[['CORE','MEAN','TRANSFER'],['CORE','NET_LCB','TRANSFER'],['CORE','DIAG_LCB','TRANSFER'],['CORE','ENTROPIC','TRANSFER'],['CORE','WITNESS','TRANSFER'],['FISH','MEAN','TRANSFER'],['INTERACTION','MEAN','TRANSFER'],['CORE','MEAN','LOCAL']]
CONTROLS=['COMPACT_GEOM','KX5','SX2','NORETAIN','R05']

def source_key(r):return (r['seed'],r['color'],tuple(r['history']),r['stage'],r['current'],r['previous'],'GEOM')

def load_rows():
    rows=[];counts=C.Counter();locks={};shards=[]
    def record(r,source,prior=False):
        a,b=r['current'],r['previous'];x=features(r['snapshot'],r['seed'],a,b)
        z=r['delta']['GEOM']
        rows.append(dict(family=r['family'],seed=r['seed'],color=r['color'],history=r['history'],stage=r['stage'],current=a,previous=b,x=x,z=z,source=source,prior=prior,provenance=[source]))
        counts[source]+=1
    for split in ('RETAINED','HIST','TRAIN','TEST'):
        lp=P92/f'{split}_LOCK.json';locks['P92/'+split]=sha(lp)
        for e in oldlocked(P92,split):
            for r in e['roots']:
                for k in (1,2):
                    rd=r['readouts'][str(k)];a,b=rd['a'],rd['prev']
                    if a==b:continue
                    ca,cb=r['cont'][str(a)]['GEOM'],r['cont'][str(b)]['GEOM']
                    record(dict(family=r['family'],seed=r['seed'],color=r['color'],history=r['history'],stage=k,current=a,previous=b,snapshot=r['stages'][str(k)],delta={'GEOM':[cb['payoff']-ca['payoff'],cb['own_nn']-ca['own_nn']]}),'P92/'+split,True)
    for split in ('HIST','TRAIN'):
        locks['P93/'+split]=sha(T93/f'{split}_LOCK.json')
        for e in oldlocked(T93,split):
            for r in e['pairs']:record(r,'P93/'+split)
    from collect94 import locked
    for split in ('HIST','TRAIN'):
        locks['P94/'+split]=sha(T/f'{split}_LOCK.json')
        for e in locked(T,split):
            for r in e['pairs']:record(r,'P94/'+split)
    unique={};dups=[]
    for r in rows:
        key=source_key(r)
        if key in unique:
            old=unique[key]
            if old['z']!=r['z'] or not np.allclose(old['x'],r['x'],atol=1e-12,rtol=0):raise ValueError('same state/label identity has inconsistent data')
            dups.append(dict(key=list(key),sources=[old['source'],r['source']]))
            provenance=old['provenance']+r['provenance']
            if old['prior'] and not r['prior']:unique[key]=r
            unique[key]['provenance']=provenance
        else:unique[key]=r
    return list(unique.values()),dict(raw_counts=dict(counts),raw_rows=len(rows),unique_rows=len(unique),duplicates=dups,locks=locks)

def weighted(rows,sp,k):
    z=[r for r in rows if (k is None or r['stage']==k) and (sp['transfer'] or not r['prior'])]
    key=lambda r:(r['family'],'PRIOR' if r['prior'] else r['source'])
    ct=C.Counter(key(r) for r in z)
    return [(r,(.5 if r['prior'] else 1.)/ct[key(r)]) for r in z]

def witness_fit(wr,sp,seed):
    families=sorted({r['family'] for r,w in wr});fi={f:i for i,f in enumerate(families)}
    ix=np.array([fi[r['family']] for r,w in wr]);ww=np.array([w for r,w in wr]);cs=np.array([cell(r['x'],sp) for r,w in wr]);net=np.array([r['z'][0]-PRICE*r['z'][1] for r,w in wr]);rng=np.random.default_rng(seed)
    F=np.vstack([np.ones(len(families)),rng.exponential(size=(32,len(families)))])
    A=[]
    for mul in F:
        w=ww*mul[ix];A.append([float(np.sum(w[cs==c]*net[cs==c])/w.sum()) for c in range(8)])
    result=binary_witness(A)
    return dict(result,observed_cells=sorted(set(map(int,cs))),law_context_gains=A,family_ids=families,family_weight_draws=F.tolist(),scope='Bayesian-bootstrap working finite law set on pooled stage1/2 population; each shared family draw induces all stage-context gains; deterministic policies',seed=seed)

def fit(rows,sp):
    out={};digest=int(hashlib.sha256(json.dumps(sp,sort_keys=True).encode()).hexdigest()[:8],16)
    if sp['kind']=='WITNESS':
        wr=weighted(rows,sp,None)
        if wr:
            common=witness_fit(wr,sp,202611309400+digest)
            out={str(k):common for k in (1,2) if any(r['stage']==k for r,w in wr)}
        return dict(spec=sp,model=out)
    for k in (1,2):
        wr=weighted(rows,sp,k)
        if not wr:continue
        out[str(k)]=jointfit([([r['x'][i] for i in ids(sp)],r['z'],w) for r,w in wr],['FRG94',sp['features']])
    return dict(spec=sp,model=out)

def assess(g,rows):
    f=C.defaultdict(list)
    for r in rows:
        u=gain(g,r['x'],r['stage'])['gain']>0;d,c=r['z'];f[r['family']].append((d-PRICE*c)*u)
    return dict(net=statistics.mean(statistics.mean(v) for v in f.values()) if f else 0.,families=len(f),rows=len(rows))

def phenotype_credit():
    old=read(P93/'CANDIDATES93.json');ls=read(T93/'ARENA_LOCK.json');fs=C.defaultdict(lambda:C.defaultdict(list))
    for e in oldlocked(T93,'ARENA'):
        for a in old['candidates']:
            g=e[a];f=json.dumps(g['job']['family'],separators=(',',':'));fs[f][a].append(g['payoff']-PRICE*g['own_nn'])
    out={}
    for field,values in dict(features=['CORE','FISH','JOINT'],kind=['GAUSS','CAT','RISK'],transfer=[True,False]).items():
        for val in values:
            yes=[a for a,g in old['candidates'].items() if g['spec'][field]==val];no=[a for a,g in old['candidates'].items() if g['spec'][field]!=val];v=[]
            for q in fs.values():v.append(statistics.mean(statistics.mean(q[a]) for a in yes)-statistics.mean(statistics.mean(q[a]) for a in no))
            out[field+'='+str(val)]=dict(mean=statistics.mean(v),variance=statistics.variance(v),families=len(v),yes=yes,no=no)
    return out,old

def weights(credit,old):
    mapping={'CORE':'features=CORE','FISH':'features=FISH','INTERACTION':'features=JOINT','MEAN':'kind=GAUSS','NET_LCB':'kind=RISK','DIAG_LCB':'kind=RISK','ENTROPIC':'kind=RISK','WITNESS':'kind=CAT','TRANSFER':'transfer=True','LOCAL':'transfer=False'}
    oldtoken={'INTERACTION':'JOINT','MEAN':'GAUSS','NET_LCB':'RISK','DIAG_LCB':'RISK','ENTROPIC':'RISK','WITNESS':'CAT'}
    w={}
    for t in TOKENS:
        c=credit[mapping[t]];prior=old['weights'][oldtoken.get(t,t)]['multiplicity'];n=c['families'];shrunk=c['mean']*n/(n+8.)
        mass=prior*math.exp(max(-1.,min(1.,shrunk/.05)))
        w[t]=dict(prior=prior,association=c['mean'],family_variance=c['variance'],families=n,shrunk=shrunk,mass=mass,credit_source=mapping[t],initialization='explicit mapped old phenotype proposal prior; new operator benefit not asserted')
    total=sum(v['mass'] for v in w.values());N=16384
    floors={t:max(1,int(N*v['mass']/total)) for t,v in w.items()}
    while sum(floors.values())<N:
        t=max(TOKENS,key=lambda t:N*w[t]['mass']/total-floors[t]);floors[t]+=1
    for t,v in w.items():v.update(probability=v['mass']/total,multiplicity=floors[t],bank_probability=floors[t]/N)
    return w

def consumed_contract():
    p=D/'input/QUARTZ_THEORY_CONTRACTS.json';x=read(p)
    archive=D/'input/QUARTZ_FRG_THEORY_HANDOFF_20261130.zip'
    expected_zip='646631200349b8f56ee065ebade70b3384db519ca0e00410b4ff4a7c31347b31'
    if sha(archive)!=expected_zip:raise ValueError('immutable input ZIP bytes changed')
    with zipfile.ZipFile(archive) as z:
        if z.read('quartz_frg_theory_20261130/QUARTZ_THEORY_CONTRACTS.json')!=p.read_bytes():raise ValueError('extracted contract differs from ZIP member')
    expected={'PairedContinuationLabel','JointLawWitness','ConnectionDiagnostic','RobustRetention','ExperimentStream','ContextIdentity'}
    if not expected<=set(x['records']):raise ValueError('Missing attached FRG contract')
    if x['units']['source_small_nn_lambda']!='1/100':raise ValueError('price contract changed')
    z=dict(contract_sha256=sha(p),source_pin=x['source_pin'],zip_sha256=sha(archive),zip_member_byte_identity=True,consumed_records=sorted(expected),runtime_target=dict(D='Y_previous-Y_current',F='future_calls_previous-future_calls_current',Z='D-.01*F',fixed_acquisition='SX2',continuation='GEOM'),source_map={'JointLawWitness':'MNIW mean covariance or shared-family finite law vertices','RobustRetention':'<=8-cell deterministic common-law mask enumeration','ExperimentStream':'parent frozen CAL/ARENA family blocks','ConnectionDiagnostic':'separate parent diagnostic; no invented bound'},unknown_uniform_error=None,evidence='implementation input contract, not empirical certification')
    (D/'FRG_INPUT_CONSUMPTION94.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');return z

def main():
    contract=consumed_contract();rows,counts=load_rows();actual=[r for r in rows if not r['prior']];families=sorted({r['family'] for r in actual});assert len(families)>=3
    memo={}
    def cv(sp):
        key=json.dumps(sp,sort_keys=True)
        if key not in memo:
            out=[];cases=[]
            for i in range(3):
                vf=set(families[i::3]);g=fit([r for r in rows if r['family'] not in vf],sp);val=[r for r in actual if r['family'] in vf];out.append(assess(g,val))
                cases.extend(round(1e6*assess(g,[r for r in val if r['stage']==k])['net']) for k in (1,2))
            n=sum(q['families'] for q in out);memo[key]=(sum(q['net']*q['families'] for q in out)/n,cases,out)
        return memo[key]
    genes={f'F{i:02}':g for i,g in enumerate(BASE)};scores={a:cv(compile94(g)) for a,g in genes.items()};credit,old=phenotype_credit();w=weights(credit,old)
    pop=list(genes.values());sc={i:scores[a][1] for i,a in enumerate(genes)};ident={tuple(g):a for a,g in genes.items()};bank=[t for t,v in w.items() for _ in range(v['multiplicity'])];used={json.dumps(compile94(g),sort_keys=True) for g in pop};rng=random.Random(202611309404);children=[]
    for a in sorted(genes,key=lambda a:(scores[a][0],a))[:3]:
        parent_spec=compile94(genes[a])
        for it in range(1,4001):
            partner=_lexicase(pop,sc,rng);g=_mutate(_cross(genes[a],partner,rng,6),rng,bank,6);sp=compile94(g);key=json.dumps(sp,sort_keys=True)
            inherited=[k for k in ('features','kind') if sp[k]==parent_spec[k] and parent_spec[k] in g and parent_spec[k] in genes[a]]
            if key not in used and inherited:
                name=f'FX{len(children)}';genes[name]=g;scores[name]=cv(sp);used.add(key);children.append(dict(id=name,parents=[a,ident[tuple(partner)]],genes=g,attempt=it,compiled=sp,inherited_effective_fields=inherited));break
        else:raise RuntimeError('no meaningful novel child for '+a)
    models={a:dict(fit(rows,compile94(g)),genes=g) for a,g in genes.items()}
    out=dict(candidates=models,arms=CONTROLS+list(models),controls=CONTROLS,weights=w,phenotypecredits=credit,children=children,cv={a:dict(net=v[0],cases=v[1],folds=v[2]) for a,v in scores.items()},counts=dict(counts,actual_families=len(families)),inputhashes=dict(contract=contract['contract_sha256'],old_candidates=sha(P93/'CANDIDATES93.json'),old_arena_lock=sha(T93/'ARENA_LOCK.json'),ga_ops=sha(P89/'ga_ops89.py'),fit=sha(D/'fit94.py'),policy=sha(D/'policy94.py'),plan=sha(D/'PLAN94.json')),assimilation=dict(new_once='Origin93 ARENA48 families',inherited='Origin93 weights encode existing91/92 chain; historical mass not added again',scope='phenotype proposal associations, confounded; development CV, fresh94 CAL/ARENA separate'),working_model=dict(price=PRICE,kappa=1,beta=2,witness_vertices=33,witness_cells=8,entropy='moment-matched Gaussian posterior-mean approximation; no Student MGF',unknown_uniform_error=None))
    (D/'CANDIDATES94.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print('FIT94',out['counts'],'children',children,flush=True)
    for a,v in scores.items():print(a,genes[a],v[0],flush=True)
if __name__=='__main__':main()
