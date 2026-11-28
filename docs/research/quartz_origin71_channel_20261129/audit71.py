"""Independent scalar conditional likelihood and actual chronology using Origin70 audit."""
from plan71 import D,T,P,SEEDS,EXTRA,NOVEL,TRANSFER,ALL,ARMS,DEV,sha,read,raw
from collections import Counter,defaultdict
import sys,json,gzip,math,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(P));import audit70 as old
a=old.a;core65=old.core65;core66=old.core66
POLICIES=('O70','NOBUY','POOL','COND','CUTG','CUTS','ROB0','ROB')
DV=old.DV
close=old.close
features=old.features
summary=old.summary
check_resident=old.check_resident
check_dev=old.check_dev
def scalar_basis(x,center,d,kind):
    y=[v-w for v,w in zip(x,center)]
    s=y[2:12];g=y[12:33];cross=[y[7]*y[i] for i in (26,29,32)]
    if kind=='CUTG':g=[0.]*21;cross=[0.]*3
    elif kind=='CUTS':s=[0.]*10;cross=[0.]*3
    else:assert kind=='COND'
    v=s+g+cross
    return [t*w for t in (1,(d[0]+d[1])/2,(d[0]-d[1])/2,int(d==(0,0))) for w in v]
def distribution(model,x,op,kind):
    p,L=old.distribution(model,x,op)
    if kind=='POOL':return p,L
    q=[]
    for d,l in zip(DV,L):
        h=scalar_basis(x,model['center'][str(op)],d,kind)
        z=[math.log(v)+math.fsum(w*f for w,f in zip(row,h)) for v,row in zip(l,model['channel_coef'])]
        e=[math.exp(v-max(z)) for v in z];s=math.fsum(e);q.append([v/s for v in e])
    return p,q
def decide(pre,doc,pol):
    if pol=='O70':
        z=old.decide(pre,doc['O70'],'BAYES');z['policy']='O70';return z
    md=doc['joint'];kind='POOL' if pol=='POOL' else pol if pol in ('CUTG','CUTS') else 'COND'
    S={str(op):summary(*distribution(md,features(pre,op),op,kind)) for op,m in pre['targets']}
    robust=pol in ('ROB0','ROB');key='rob' if robust else 'g'
    opts=[(0,pre['incumbent'],0.)]+[(op,m,S[str(op)][key]) for op,m in pre['targets']]
    _,b,B=max(opts,key=lambda z:(z[2],z[0]==0,-z[1]))
    cs={str(op):(S[str(op)]['rob_post_value'] if robust else S[str(op)]['post_value'])-B-.002 for op,m in pre['targets']}
    op=0 if pol in ('NOBUY','ROB0') else max([0,*map(int,cs)],key=lambda i:(cs.get(str(i),0),-i))
    return dict(policy=pol,op=op,nobuy=b,baseline=B,net=cs,beliefs=S)
def check_policy(r,pol,model):
    pre=check_resident(r['history'],r)
    if pre is None:assert 'gvoc70' not in r;return r['move']
    z=r['gvoc70'];d=decide(pre,model,pol);record=z['decision']
    close(d,record)
    assert r['resident70']['op']==d['op']
    op=d['op'];a0=pre['incumbent']
    if op:
        v=r['allocation65']['steps'][-1][1];obs=0 if v< -1/3 else 2 if v>1/3 else 1
        s=d['beliefs'][str(op)];g=s['rz'][obs] if pol=='ROB' else s['gz'][obs]
        m=dict(pre['targets'])[op] if g>0 else a0
    else:obs=None;m=d['nobuy']
    assert z['observation']==obs and z['chosen']==m
    a.CT['policy_'+pol+'_root']+=1;a.CT['policy_'+pol+'_switch']+=m!=a0;a.CT['policy_'+pol+'_buy']+=op!=0
    return m
def check_game(g,start,color,policy,regime=None,model=None,force=None):
    h=list(start);ct=Counter()
    for i,r in enumerate(g['rows']):
        side=1-2*(len(h)%2);q=side==color;aa,bb=a.v.orient(h,7);bd,g0=a.v.base(aa,bb,7)
        assert r['history']==h and r['move'] in bd and r['played'] in bd and r['ply']==len(h) and r['player']==side and r['arm']==('Q' if q else 'B') and r['lock']==q
        actual=regime if regime is not None and i else policy;pol='MA4' if actual=='G68' else actual
        if q:
            if pol in POLICIES:pass
            elif pol=='MA4':core65.check_new(h,r,'MA4')
            else:
                # Reuse older independent H4/FREE per-root logic from audit64.
                z=r['partial'];assert bool(z)==(g0 is None);cap=20
                if z:
                    bds=a.replay_proof(h,7,z)
                    if z['cert'] is not None:
                        assert r['kind']=='PARTIAL47' and r['move']==z['cert'];a.vote(h,7,r,True,cap)
                    else:
                        rr=r
                        if pol=='FREE':
                            e=r['early'];assert e['op']==8 and ('select63' in r)==e['reached']
                            if e['reached']:rr=core65.old.check_select(h,r,bds,'FREE')
                            rr=dict(rr,early=dict(rr['early'],op=1))
                        a.inspect_early(h,rr,bds,dict(horizon=4),'STOP')
                        a.vote(h,7,rr,True,rr['cap'],rr['original_move'])
                        assert rr['move']==a.v.changed(rr['original_move'],rr['votes'],bds,7)
                else:a.vote(h,7,r,True,cap)
                a.cache_check(h,r)
        else:
            assert not r['partial'] and 'allocation65' not in r;a.vote(h,7,r,False,32);a.cache_check(h,r)
        played=r['move']
        if q and actual in POLICIES:played=check_policy(r,actual,model)
        elif q and actual=='G68':played,cost=old.old.check_evidence(r,'G68',{'G68':model['G68']});assert cost==0
        else:assert 'evidence69' not in r and 'gvoc70' not in r
        if i==0 and force is not None:assert q and force in r['allocation65']['safe'];played=force
        assert r['played']==played
        tag='Q' if q else 'B'
        for k,f in [('nn','actual_nn'),('logical','nn'),('cpu','cpu_ns'),('wall','wall_ns')]:
            assert type(r[f]) is int and r[f]>=0;ct[tag+k]+=r[f]
        ct[tag+'moves']+=1;ct['moves']+=1;h.append(r['played'])
    aa,bb,w=a.v.replay(h,7);assert h==g['history'] and (w or aa|bb==a.v.G[7][1]) and w==g['winner'] and g['score2']==1+color*w
    assert g['actual_nn']==ct['Qnn']+ct['Bnn'] and g['nn']==ct['Qlogical']+ct['Blogical'] and g['targets']==g['switches']==0
    ct.update(games=1,score2=g['score2'],wins=int(g['score2']==2),draws=int(g['score2']==1),losses=int(g['score2']==0),targets=0,switches=0);return dict(ct)

def shard(arg):
    mode,meta=arg;a.CT.clear();a.EX.clear();f=T/meta['file'];assert sha(f)==meta['sha256'];pl=read(D/'PLAN.json');ct=Counter();rows=[];model=read(D/'MODEL.json') if mode!='DEV' else None
    def count(c):
        ct['games']+=1;ct['moves']+=c['moves'];ct['physical']+=c['Qnn']+c['Bnn'];ct['logical']+=c['Qlogical']+c['Blogical']
    for z in raw(f):
        if mode=='DEV':
            j=z['job'];assert j==pl['roots'][j['id']];ac,x=check_dev(j,z)
            for c in ac.values():count(c)
            for r in z['operations'].values():ct['requests']+=1;ct['diagnostic_physical']+=r['actual_nn'];ct['diagnostic_logical']+=r['nn'];ct['extra_physical']+=r['operation66']['extra_physical']
            ct['roots']+=1;rows.append(x)
        else:
            g=z['H4'];j=pl['jobs'][g['job']['id']];seed=g['seed'];color=g['color'];ac={};assert j['panel']==mode
            for arm in ARMS:
                g=z[arm];assert g['job']==j and g['seed']==seed and g['color']==color and g['policy']==arm and g['regime'] is None and g['force'] is None
                c=check_game(g,j['opening'],color,arm,model=model);ac[arm]=c;count(c)
            ct['episodes']+=1;rows.append(dict(id=j['id'],seed=seed,color=color,geometry=j['geometry'],arms=ac,pairs={arm:dict(delta2=z[arm]['score2']-z['H4']['score2'],diverged=z[arm]['history']!=z['H4']['history']) for arm in ARMS if arm!='H4'}))
    assert dict(ct)==meta['counts'],(ct,meta['counts'])
    return rows,dict(a.CT),[(list(k),v) for k,v in a.EX.items()]
def main(mode):
    lock=read(T/(mode+'_LOCK.json'));assert lock['plan']==sha(D/'PLAN.json') and lock['source']==sha(D/'games71.py') and lock['eval_source']==sha(D/'eval71.py') and lock['gvoc_source']==sha(D/'channel71.py') and lock['binary']==sha(T/'mcts_demo')
    assert lock['model']==(None if mode=='DEV' else sha(D/'MODEL.json'))
    pl=read(D/'PLAN.json');rr=[];ct=Counter();ex=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        for r,c,xx in pool.map(shard,[(mode,m) for m in lock['files']]):rr+=r;ct.update(c);ex+=xx
    if mode=='DEV':assert sorted(r['id'] for r in rr)==list(range(1307))
    else:
        seeds={'MAIN':SEEDS,'ARCHIVE':EXTRA,'NOVEL':NOVEL,'TRANSFER':TRANSFER}[mode]
        assert {(r['id'],r['seed'],r['color']) for r in rr}=={(j['id'],s,c) for j in pl['jobs'] if j['panel']==mode for s in seeds for c in (-1,1)}
        assert len(rr)==(336 if mode=='MAIN' else 72)
    assert ct['cache_physical']==lock['counts']['physical']+lock['counts'].get('diagnostic_physical',0) and ct['cache_logical']==lock['counts']['logical']+lock['counts'].get('diagnostic_logical',0)
    out=dict(rows=rr,proof=dict(ct),exact=ex,lock_sha256=sha(T/(mode+'_LOCK.json')),counts=lock['counts'])
    with gzip.open(T/(mode+'_AUDIT.json.gz'),'wt',compresslevel=6) as f:json.dump(out,f,allow_nan=False,separators=(',',':'))
    print(mode,'AUDIT',len(rr),dict(ct),flush=True)
if __name__=='__main__':main(sys.argv[1])
