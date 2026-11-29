"""TRAIN-only occupancy fit, family OOF mutation, CAL selection; no TEST read."""
import gzip,json,math,random
from collections import Counter
from paths90 import D,T,P89,read,sha
from policy90 import fit_policy,choose_root,metrics,family_id,score
from rescue88 import descriptors
from ga_ops89 import _lexicase,_cross,_mutate
TOKENS=('NEXT','FULL','MEAN','CANTELLI','KL','GAUSS','NONE','GEO','INFO','JOINT','ADD','SHRINK','GLOBAL')
BASE=[['NEXT','MEAN','GEO'],['NEXT','MEAN','INFO'],['NEXT','MEAN','JOINT'],['NEXT','MEAN','ADD'],['NEXT','CANTELLI','JOINT'],['NEXT','KL','JOINT'],['NEXT','MEAN','SHRINK'],['FULL','MEAN','JOINT'],['FULL','GAUSS'],['NEXT','NONE']]
def compile90(genes):
    z=dict(mode='NEXT',gate='MEAN',cell='GEO',continuation='GEOM',alpha=.05,epsilon=.01)
    for token in genes:
        if token not in TOKENS:raise ValueError(token)
        if token in ('NEXT','FULL'):z['mode']=token
        elif token in ('MEAN','CANTELLI','KL','GAUSS','NONE'):z['gate']=token
        else:z['cell']=token
    if z['gate'] in ('GAUSS','NONE'):z['cell']='GLOBAL'
    if z['gate']=='NONE':z['mode']='NEXT'
    return z
def load_rows(split):
    if split not in ('TRAIN','CAL'):raise ValueError('fitting may read only TRAIN/CAL')
    lock=read(T/f'{split}_LOCK.json')
    assert lock['plan']==sha(D/'PLAN90.json')
    if 'runner' in lock:assert lock['runner']==sha(D/'collect90.py')
    rows=[];seen=set()
    for entry in lock['files']:
        file=T/entry['file'];assert sha(file)==entry['sha256']
        with gzip.open(file,'rt') as stream:
            for line in stream:
                episode=json.loads(line);assert episode['job']['split']==split
                for root in episode['roots']:
                    root=dict(root)
                    root.setdefault('seed',episode['seed']);root.setdefault('family',episode['family'])
                    root.setdefault('geometry',episode['job']['geometry'])
                    # Same history with opposite seats is not the same utility perspective.
                    key=(family_id(root),root['seed'],episode.get('color'),tuple(root['history']))
                    assert key not in seen,key
                    seen.add(key);rows.append(root)
    return rows,lock
def evaluate(model,rows,spec):
    choices=[choose_root(model,r,spec)[0] for r in rows]
    return metrics(rows,choices),choices
def case_scores(rows,choices,seeds):
    return [round(1e6*metrics([r for r in rows if r['seed']==s and r.get('geometry')==g],[a for r,a in zip(rows,choices) if r['seed']==s and r.get('geometry')==g])['net']) for s in seeds for g in ('central','whole')]
def acquisition_replay(train,cal,spec):
    groups={}
    for row in train:groups.setdefault(family_id(row),[]).append(row)
    ids=sorted(groups);budget=sum(float(r.get('collection_nn',r.get('label_nn',sum(v.get('nn',v.get('all_nn',0)) for modes in r['cont'].values() for v in modes.values())))) for r in train)/2
    costs={f:sum(float(r.get('collection_nn',r.get('label_nn',sum(v.get('nn',v.get('all_nn',0)) for modes in r['cont'].values() for v in modes.values())))) for r in rr) for f,rr in groups.items()}
    out={}
    for kind in ('FIRST','ENTROPY','EVSI'):
        remaining=set(ids);picked=[];used=0.;rows=[]
        while remaining:
            model=fit_policy(rows,spec)
            def value(f):
                if kind=='FIRST':return 0.
                eligible=[r for r in groups[f] if int(r['choices']['GEOM']['k'])<4]
                if not eligible:return 0.
                vals=[]
                for r in eligible:
                    ch=r['choices']['GEOM'];snap=r['stages'][str(ch['k'])]
                    vals.append(descriptors(snap,r['seed'],ch['a'])[5] if kind=='ENTROPY' else score(model,snap,r['seed'],ch['a'],spec)['evsi'])
                # Common observed mean family cost makes the EVSI rate ordering
                # equivalent to EVSI until a predictive label-cost model exists.
                estimate=(used/len(picked)) if picked and used else 1.
                return sum(vals)/len(vals)/(estimate if kind=='EVSI' else 1.)
            f=min(remaining,key=lambda f:(-value(f),f));remaining.remove(f)
            if used+costs[f]>budget:continue
            picked.append(f);rows.extend(groups[f]);used+=costs[f]
        model=fit_policy(rows,spec);result,_=evaluate(model,cal,spec)
        out[kind]=dict(families=picked,n=len(rows),calls=used,budget=budget,cal=result)
    return dict(scope='retained-data replay only; no fresh calls; identical measured collection-call cap; whole-family costs known from retained receipts, families exceeding remaining cap skipped; collection includes ancillary native tests and three continuation modes',spec=spec,strategies=out)
def fit_all(train,cal,plan,ga):
    fam=sorted({family_id(r) for r in train})
    assert not set(fam)&{family_id(r) for r in cal}
    cache={}
    def cv(spec):
        key=json.dumps(spec,sort_keys=True)
        if key in cache:return cache[key]
        result=[];choices=[];nfold=min(3,len(fam))
        if nfold<2:
            m=fit_policy([],spec);result=train;choices=[choose_root(m,r,spec)[0] for r in train]
        else:
            for i in range(nfold):
                held=set(fam[i::nfold]);tr=[r for r in train if family_id(r) not in held];va=[r for r in train if family_id(r) in held]
                m=fit_policy(tr,spec);result.extend(va);choices.extend(choose_root(m,r,spec)[0] for r in va)
        cache[key]=(metrics(result,choices),case_scores(result,choices,plan['seeds']))
        return cache[key]
    genes={f'O{i:02}':g for i,g in enumerate(BASE)}
    initial={a:cv(compile90(g)) for a,g in genes.items()}
    old=read(P89/'MODEL89.json')['weights'];weights={}
    for token in TOKENS:
        prior=old.get('CAT' if token=='MEAN' else 'DOWN' if token=='CANTELLI' else token,{}).get('multiplicity',8)
        yes=[initial[a][0]['net'] for a,g in genes.items() if token in g];no=[initial[a][0]['net'] for a,g in genes.items() if token not in g]
        credit=sum(yes)/len(yes)-sum(no)/len(no) if yes and no else 0.
        weights[token]=dict(prior=prior,credit=credit,multiplicity=max(1,min(48,round(prior*math.exp(max(-1,min(1,credit/.05)))))))
    bank=[t for t in TOKENS for _ in range(weights[t]['multiplicity'])];pop=list(genes.values())
    scores={i:initial[a][1] for i,a in enumerate(genes)};identity={tuple(g):a for a,g in genes.items()};rng=random.Random(202611309002)
    canon=lambda g:json.dumps(compile90(g),sort_keys=True)
    used={canon(g) for g in pop};children=[]
    for a in sorted(genes,key=lambda a:(sum(initial[a][1]),a))[:3]:
        for attempt in range(1,3001):
            partner=_lexicase(pop,scores,rng);g=_mutate(_cross(genes[a],partner,rng,6),rng,bank,6)
            if canon(g) not in used and set(g)&set(genes[a]):
                name=f'OX{len(children)}';used.add(canon(g));genes[name]=g;children.append(dict(id=name,parents=[a,identity[tuple(partner)]],genes=g,attempt=attempt));break
        else:raise RuntimeError(f'no novel rescue mutation {a}')
    grammars={};calmet={};cross={}
    for a,g in genes.items():
        spec=compile90(g);model=fit_policy(train,spec);mm,_=evaluate(model,cal,spec)
        grammars[a]=dict(spec=spec,model=model,genes=g);calmet[a]=mm;cross[a]=cv(spec)[0]
    valid=[a for a,m in calmet.items() if m['net']>1e-12 and m['d']>=0]
    legacy_valid=[a for a in valid if calmet[a]['sensitivity']>=0]
    legacy_selected=max(legacy_valid,key=lambda a:(calmet[a]['net'],-calmet[a]['cost'],a)) if legacy_valid else 'GEOM'
    selected=max(valid,key=lambda a:(calmet[a]['net'],-calmet[a]['cost'],a)) if valid else 'GEOM'
    native_metrics={a['id']:metrics(cal,[a['id']]*len(cal)) for a in ga['children']}
    native=max(native_metrics,key=lambda a:(native_metrics[a]['net'],-native_metrics[a]['cost'],a))
    evolved=max((c['id'] for c in children),key=lambda a:(cross[a]['net'],a))
    aliases=dict(CHOSEN=selected,CAT='O01',NOINFO='O00',JOINT='O02',ADD='O03',CANTELLI='O04',KL='O05',SHRINK='O06',FULL_CAT='O07',GAUSS='O08',EVOLVED=evolved)
    arena=['GEOM','NATIVE_GEOM','COMPACT_GEOM','KX5','FULL_G',native];used_targets={'GEOM'}
    for alias in ['CHOSEN','JOINT','ADD','SHRINK','CANTELLI','KL','GAUSS','NOINFO','EVOLVED','CAT']:
        target=aliases[alias]
        if target not in used_targets and len(arena)<14:
            arena.append(alias);used_targets.add(target)
    replay=acquisition_replay(train,cal,compile90(['NEXT','MEAN','JOINT']))
    return dict(grammars=grammars,aliases=aliases,selected=selected,native=native,native_cal=native_metrics,arena_arms=arena,weights=weights,children=children,cv=cross,cal=calmet,acquisition=replay,train_n=len(train),cal_n=len(cal),price=.01,history_pool='none in on-policy fit; historical89 only changes proposal priorities',legacy_C0_selected=legacy_selected,selection='CAL family-mean GEOM-continuation net>0 and signed payoff>=0; C0 is diagnostic; otherwise frozenGEOM',uncertainty='posterior/model conditional; no population NI certificate')
def main():
    plan=read(D/'PLAN90.json');ga=read(D/'GA90.json');train,trlock=load_rows('TRAIN');cal,calock=load_rows('CAL')
    model=fit_all(train,cal,plan,ga)
    model.update(plan=sha(D/'PLAN90.json'),ga=sha(D/'GA90.json'),train_lock=sha(T/'TRAIN_LOCK.json'),cal_lock=sha(T/'CAL_LOCK.json'),fit=sha(D/'fit90.py'),policy=sha(D/'policy90.py'),old89_model=sha(P89/'MODEL89.json'),train_binary=trlock.get('binary'),cal_binary=calock.get('binary'))
    (D/'MODEL90.json').write_text(json.dumps(model,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print('FIT90',len(train),len(cal),'selected',model['selected'],'native',model['native'],'arena',model['arena_arms'],flush=True)
    for a,z in model['cal'].items():print(a,model['grammars'][a]['genes'],'OOF',model['cv'][a],'CAL',z,flush=True)
    print('ACQUISITION',model['acquisition'],flush=True)
if __name__=='__main__':main()
