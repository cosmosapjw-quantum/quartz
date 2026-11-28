"""Independent coordinate and native chronology audit; scalar belief and decision check."""
from plan70 import D,T,P,SEEDS,EXTRA,NOVEL,TRANSFER,ALL,ARMS,DEV,sha,read,raw
from collections import Counter,defaultdict
import sys,json,gzip,math,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(P));import audit69 as old
a=old.a
core66=old.old.old.old
core65=core66.old
POLICIES=('NOBUY','BAYES','FISH','EFE','ROB0','ROB')
DV=[(a/2,b/2) for a in range(-2,3) for b in range(-2,3)]
def close(a,b):
    if isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):close(x,y)
    elif isinstance(a,dict):
        assert set(a)==set(b)
        for k,v in a.items():close(v,b[k])
    elif a is None or isinstance(a,str):assert a==b
    else:assert abs(a-b)<=1e-11,(a,b)
def features(pre,op):
    aa=pre['incumbent'];bb=dict(pre['targets'])[op];ed={m:(n,w,p) for m,n,w,p in pre['edges']};bd={m:(l,u) for m,l,u in pre['bounds']}
    def val(m):
        n,w,_=ed[m];lo,hi=bd[m]
        if lo==hi:return lo
        return min(hi,max(lo,w/n)) if n else None
    x,y=val(aa),val(bb);va=x or 0;vb=y or 0
    row=[1,int(op==5),len(pre['history'])/49,len(pre['safe'])/len(ed),va,vb,int(y is None),(vb-va)/2,ed[bb][0]/4,ed[aa][0]/4,ed[bb][2],ed[aa][2]]
    g=dict(pre['geometry'])
    def vec(m):
        v=g[m];return [1-1/(1+c) for c in v[:6]]+[v[6]/max(1,v[7])]
    u,v=vec(aa),vec(bb)
    return row+u+v+[(b-a)/2 for a,b in zip(u,v)]
def summary(p,L):
    j=[[p[i]*L[i][z] for i in range(25)] for z in range(3)];q=[math.fsum(x) for x in j];post=[[v/w for v in x] for w,x in zip(q,j)]
    def means(v):return [math.fsum(x*d[k] for x,d in zip(v,DV)) for k in (0,1)]
    m=means(p);m0=[means(v) for v in post];g=sum(m)/2;gz=[sum(v)/2 for v in m0];rob=min(m);rz=[min(v) for v in m0]
    v=math.fsum(w*max(0,x) for w,x in zip(q,gz));rv=math.fsum(w*max(0,x) for w,x in zip(q,rz));var=math.fsum(w*(x-g)**2 for w,x in zip(q,gz))
    pi=1/(1+math.exp(-g/.1));fish=pi*(1-pi)*var/.2
    smooth=math.fsum(w*.1*math.log1p(math.exp(x/.1)) for w,x in zip(q,gz))-.1*math.log1p(math.exp(g/.1))
    def H(v):return -math.fsum(x*math.log(x) for x in v if x)
    mi=H(p)-sum(w*H(x) for w,x in zip(q,post))
    fkl=.5*math.fsum(w*math.fsum((x-y)**2/y for x,y in zip(v,p)) for w,v in zip(q,post))
    def marginal(v,k):return [sum(v[i] for i,d in enumerate(DV) if d[k]==d0/2) for d0 in range(-2,3)]
    i1,i2=[H(marginal(p,k))-sum(w*H(marginal(v,k)) for w,v in zip(q,post)) for k in (0,1)]
    return dict(mean=m,g=g,gz=gz,rob=rob,rz=rz,q=q,prior=p,post=post,evsi=max(0,v-max(0,g)),post_value=v,rob_post_value=rv,rob_evsi=rv-max(0,rob),fish=fish,smooth=smooth,var=var,mi=mi,fisher_kl=fkl,coinfo=i1+i2-mi,mi_F=i1,mi_M=i2)
def distribution(model,x,op):
    v=[(b+math.fsum(w*y for w,y in zip(row,x)))/model['temperature'] for b,row in zip(model['offset'],model['coef'])]
    m=max(v);p=[math.exp(y-m) for y in v];s=math.fsum(p);p=[y/s for y in p]
    return p,model['channel'][str(op)]
def decide(pre,model,pol):
    S={str(op):summary(*distribution(model,features(pre,op),op)) for op,_ in pre['targets']}
    robust=pol in ('ROB0','ROB');key='rob' if robust else 'g'
    opts=[(0,pre['incumbent'],0.)]+[(op,m,S[str(op)][key]) for op,m in pre['targets']]
    _,b,B=max(opts,key=lambda z:(z[2],z[0]==0,-z[1]))
    cs={}
    for op,m in pre['targets']:
        t=S[str(op)]
        V=t['rob_post_value'] if robust else max(0,t['g'])+t['fish'] if pol=='FISH' else t['post_value']
        cs[str(op)]=V-B-.002+(.02*t['mi'] if pol=='EFE' else 0)
    op=0 if pol in ('NOBUY','ROB0') else max([0,*[int(k) for k in cs]],key=lambda i:(cs.get(str(i),0),-i))
    return dict(policy=pol,op=op,nobuy=b,baseline=B,net=cs,beliefs=S)
def check_resident(h,r):
    res=r.get('resident70')
    if res is None:
        assert 'allocation65' not in r and 'operation66' not in r
        core65.check_new(h,r,'MA4');return None
    pre=res['prefix'];op=res['op'];s=r['allocation65'];bd={m:(l,u) for m,l,u in r['partial']['bounds']}
    if op==0:
        core65.check_new(h,r,'MA4');es=s['edges'];inc=s['chosen'];nn=r['nn'];phys=r['actual_nn'];assert 'operation66' not in r
    else:
        assert op in (5,6);core66.check_operation(h,r,'FOCUS' if op==5 else 'EXPAND')
        z=r['operation66'];es=z['prefix_edges'];inc=z['prefix_move'];nn=z['prefix_logical'];phys=z['prefix_physical']
    assert pre['type']=='origin70_prefix' and pre['history']==h and pre['edges']==es and pre['bounds']==r['partial']['bounds'] and pre['safe']==s['safe'] and pre['incumbent']==inc and pre['logical']==nn and pre['physical']==phys
    e={m:(n,w,p) for m,n,w,p in es};safe=[m for m in s['safe'] if bd[m][0]!=bd[m][1]]
    fs=[m for m in safe if e[m][0] and m!=inc];xs=[m for m in safe if not e[m][0] and m!=inc]
    def k(m):
        lo,hi=bd[m];n,w,p=e[m];return (min(hi,max(lo,w/n)),n,p,-m)
    targets=[]
    if fs:targets.append([5,max(fs,key=k)])
    if xs:targets.append([6,max(xs,key=lambda m:(e[m][2],-m))])
    assert targets==pre['targets'] and (op==0 or op in dict(targets))
    assert {str(m):v for m,v in pre['geometry']}==old.coordinate_counts(h,s['safe'])
    assert len(pre['geometry'])==len(s['safe'])
    assert r['actual_nn']-phys<=int(op!=0)
    a.CT['resident_roots']+=1;a.CT['geometry_candidates70']+=len(s['safe']);a.CT['resident_op'+str(op)]+=1;a.CT['resident_extra_physical']+=r['actual_nn']-phys
    return pre
def check_policy(r,pol,model):
    pre=check_resident(r['history'],r)
    if pre is None:assert 'gvoc70' not in r;return r['move']
    z=r['gvoc70'];d=decide(pre,model['joint'],pol);record=z['decision']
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
        elif q and actual=='G68':played,cost=old.check_evidence(r,'G68',{'G68':model['G68']});assert cost==0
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

def check_dev(j,z):
    gs=z['games'];assert set(gs)==set(DEV);ops=z['operations'];assert set(ops)==set(j['targets'])
    ac={};first=None
    for reg,v in gs.items():
        assert set(v)=={str(m) for m in j['force_order']}
        for m,g in v.items():
            assert g['policy']=='MA4' and g['regime']==reg and g['force']==int(m)
            ac[reg,m]=check_game(g,j['history'],j['color'],'MA4',reg,force=int(m))
            r=g['rows'][0];assert r['allocation65']==j['snapshot'] and r['partial']['bounds']==j['bounds'] and r['actual_nn']==j['root_nn'] and r['move']==j['incumbent']
            if first is None:first=r
            else:assert core66.sem({k:v for k,v in r.items() if k!='played'})==core66.sem({k:v for k,v in first.items() if k!='played'})
    result=[]
    for op,r in ops.items():
        p=check_resident(j['history'],r);assert p is not None and r['resident70']['op']==int(op)
        assert p['incumbent']==j['incumbent'] and p['edges']==j['snapshot']['edges'] and p['bounds']==j['bounds'] and p['physical']==j['root_nn']
        assert dict(p['targets'])=={int(k):v for k,v in j['targets'].items()} and r['allocation65']['steps'][:4]==j['snapshot']['steps']
        m=j['targets'][op];assert r['operation66']['target']==m
        d=[gs[reg][str(m)]['score2']-gs[reg][str(j['incumbent'])]['score2'] for reg in DEV]
        v=r['allocation65']['steps'][-1][1];obs=0 if v< -1/3 else 2 if v>1/3 else 1
        result.append(dict(op=int(op),target=m,d=d,z=obs,x=features(p,int(op)),cost=r['operation66']['extra_physical'],root_cost=r['actual_nn'],
                           own_delta=[ac[reg,str(m)]['Qnn']-ac[reg,str(j['incumbent'])]['Qnn'] for reg in DEV]))
    return ac,dict(id=j['id'],domain=j['domain'],split=j['split'],family=j['family_id'],pairs=result)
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
    lock=read(T/(mode+'_LOCK.json'));assert lock['plan']==sha(D/'PLAN.json') and lock['source']==sha(D/'games70.py') and lock['eval_source']==sha(D/'eval70.py') and lock['gvoc_source']==sha(D/'gvoc70.py') and lock['binary']==sha(T/'mcts_demo')
    assert lock['model']==(None if mode=='DEV' else sha(D/'MODEL.json'))
    pl=read(D/'PLAN.json');rr=[];ct=Counter();ex=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        for r,c,xx in pool.map(shard,[(mode,m) for m in lock['files']]):rr+=r;ct.update(c);ex+=xx
    if mode=='DEV':assert sorted(r['id'] for r in rr)==list(range(930))
    else:
        seeds={'MAIN':SEEDS,'ARCHIVE':EXTRA,'NOVEL':NOVEL,'TRANSFER':TRANSFER}[mode]
        assert {(r['id'],r['seed'],r['color']) for r in rr}=={(j['id'],s,c) for j in pl['jobs'] if j['panel']==mode for s in seeds for c in (-1,1)}
        assert len(rr)==(336 if mode=='MAIN' else 72)
    assert ct['cache_physical']==lock['counts']['physical']+lock['counts'].get('diagnostic_physical',0) and ct['cache_logical']==lock['counts']['logical']+lock['counts'].get('diagnostic_logical',0)
    out=dict(rows=rr,proof=dict(ct),exact=ex,lock_sha256=sha(T/(mode+'_LOCK.json')),counts=lock['counts'])
    with gzip.open(T/(mode+'_AUDIT.json.gz'),'wt',compresslevel=6) as f:json.dump(out,f,allow_nan=False,separators=(',',':'))
    print(mode,'AUDIT',len(rr),dict(ct),flush=True)
if __name__=='__main__':main(sys.argv[1])
