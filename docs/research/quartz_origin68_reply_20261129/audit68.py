from plan68 import D,T,P,P58,SEEDS,EXTRA,NOVEL,TRANSFER,ARMS,DEV,sha,read,raw
from collections import Counter,defaultdict
import sys,json,gzip,math,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(P));import audit67 as old
a=old.a
NEW=('OLD','GEOM','REPLY')
WINDOWS=[]
for i in range(49):
    r,c=divmod(i,7)
    for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
        if 0<=r+3*dy<=6 and 0<=c+3*dx<=6:
            WINDOWS.append(frozenset(7*(r+k*dy)+c+k*dx for k in range(4)))
assert len(set(WINDOWS))==88
def coords(h):return set(h[::2]),set(h[1::2])
def won(s):return any(w<=s for w in WINDOWS)
def bit(s):return sum(2**m for m in s)
def pattern(s,t):
    w1=set();w2=set()
    for w in WINDOWS:
        if w&t:continue
        x=w-s
        if len(x)==1:w1.update(x)
        elif len(x)==2:w2.add(tuple(sorted(x)))
    forks=[]
    for i in sorted({i for p in w2 for i in p}-w1):
        if len({y for p in w2 if i in p for y in p if y!=i and y not in w1})>=2:forks.append(i)
    return dict(wins=sorted(w1),pairs=[list(x) for x in sorted(w2)],forks=forks)
def close(x,y):
    assert len(x)==len(y) and all(abs(u-v)<=1e-12 for u,v in zip(x,y)),(x,y)
def base_features(r):
    z=r['allocation65'];aa,bb=z['chosen'],z['fallback'];ed={m:(n,w,p) for m,n,w,p in z['edges']};bd={m:(l,u) for m,l,u in r['partial']['bounds']}
    def value(m):
        n,w,p=ed[m];l,u=bd[m];return l if l==u else min(u,max(l,w/n)) if n else None
    va,vb=value(aa),value(bb);x,y=va or 0.,vb or 0.
    return aa,bb,[1,(y-x)/2,x,(ed[bb][0]-ed[aa][0])/4,ed[bb][2]-ed[aa][2],1-len(z['safe'])/len(ed),len(r['history'])/49,int(va is None),int(vb is None)]
def coordinate_candidate(h,m):
    x,y=coords(h);p=1-2*(len(h)%2);own,opp=(x,y) if p==1 else (y,x);assert m not in own|opp
    own.add(m);legal=set(range(49))-own-opp
    u,v=pattern(own,opp),pattern(opp,own)
    responses=sum(not u['wins'] or q in v['wins'] or all(q==s for s in u['wins']) for q in legal)
    return dict(move=m,own=u,opp=v,reply_count=responses,legal_count=len(legal)),(own,opp,p)
def check_probe(g,st,z):
    own,opp,p=st;ls=sorted(set(range(49))-own-opp);qs=z['queries']
    if won(own) or not ls:
        v=1. if won(own) else 0.
        assert z==dict(child=v,after=v,reply=None,kind='TERMINAL',queries=[]);return 0
    def check(q,s,t,side):
        x,y=(s,t) if p==1 else (t,s);assert (q['a'],q['b'],q['p'])==(bit(x),bit(y),side)
        assert q['legal']==sorted(set(range(49))-s-t) and len(q['prior'])==len(q['legal'])
        assert all(math.isfinite(v) and v>=0 for v in q['prior']) and abs(math.fsum(q['prior'])-1)<1e-10 and -1<=q['value']<=1
    assert len(qs) in (1,2);check(qs[0],own,opp,-p);assert z['child']==-qs[0]['value']
    wins=g['opp']['wins'];blocks=g['own']['wins']
    if wins:m,k=wins[0],'WIN'
    elif len(blocks)==1:m,k=blocks[0],'BLOCK'
    else:m,k=sorted(zip(ls,qs[0]['prior']),key=lambda v:(-v[1],v[0]))[0][0],'PRIOR'
    assert (z['reply'],z['kind'])==(m,k) and m in ls
    opp=opp|{m}
    if won(opp):assert len(qs)==1 and z['after']==-1
    elif len(ls)==1:assert len(qs)==1 and z['after']==0
    else:assert len(qs)==2;check(qs[1],own,opp,p);assert z['after']==qs[1]['value']
    return len(qs)
def check_observation(r,z,kind):
    aa,bb,x=base_features(r);assert (aa,bb)==(z['a'],z['b']) and aa!=bb
    fs={'OLD':x};cost=0
    if kind!='OLD':
        gs=[];ss=[]
        for m in (aa,bb):g,s=coordinate_candidate(r['history'],m);gs.append(g);ss.append(s)
        assert gs==z['geometry']
        def gv(g):return [len(g[k][t])/(1+len(g[k][t])) for k in ('own','opp') for t in ('wins','pairs','forks')]+[g['reply_count']/max(1,g['legal_count'])]
        l,u=map(gv,gs);fs['GEOM']=x+l+u+[(v-w)/2 for w,v in zip(l,u)]
        if kind=='REPLY':
            assert len(z['probes'])==2
            for g,s,pr in zip(gs,ss,z['probes']):cost+=check_probe(g,s,pr)
            def rv(pr):
                p=pr['queries'][0]['prior'] if pr['queries'] else []
                return [pr['child'],pr['after'],(pr['after']-pr['child'])/2,max(p,default=0),sum(v*v for v in p),int(pr['kind']=='WIN'),int(pr['kind']=='BLOCK'),int(pr['kind']=='TERMINAL')]
            l,u=map(rv,z['probes']);fs['REPLY']=fs['GEOM']+l+u+[(v-w)/2 for w,v in zip(l,u)]
        else:assert z['probes'] is None
    else:assert z['geometry'] is None and z['probes'] is None
    assert set(fs)==set(z['features']) and cost==z['probe_nn']
    for k,x in fs.items():close(x,z['features'][k])
    return fs,cost
def predict(model,x):
    def soft(m):
        z=[(o+sum(c*f for c,f in zip(w,x)))/m['temperature'] for o,w in zip(m['offset'],m['coef'])]
        e=[math.exp(v-max(z)) for v in z];return [v/sum(e) for v in e]
    r=soft(model['nonzero'])[1];q=soft(model['conditional']);g=r*(q[3]-q[0]+(q[2]-q[1])/2);return r,q,g
def check_evidence(r,kind,model):
    if 'allocation65' not in r:assert 'evidence68' not in r;return r['move'],0
    aa,bb,x=base_features(r);z=r['evidence68'];assert z['a']==aa and z['b']==bb and z['kind']==kind
    if aa==bb:assert z['chosen']==aa and z['observation'] is None and z['probe_nn']==0;return aa,0
    fs,cost=check_observation(r,z['observation'],kind);u,v,g=predict(model[kind],fs[kind])
    assert abs(u-z['r'])<1e-12 and abs(g-z['gain'])<1e-12;close(v,z['q']);assert cost==z['probe_nn']
    m=bb if z['gain']>0 else aa;assert m==z['chosen'] and (abs(g)<1e-14 or (g>0)==(z['gain']>0))
    a.CT['evidence_discord']+=1;a.CT['evidence_switch']+=m!=aa;a.CT['direct_probe_nn']+=cost
    return m,cost
def check_game(g,start,color,policy,regime=None,model=None):
    h=list(start);ct=Counter()
    for i,r in enumerate(g['rows']):
        side=1-2*(len(h)%2);q=side==color;aa,bb=a.v.orient(h,7);bd,g0=a.v.base(aa,bb,7)
        assert r['history']==h and r['move'] in bd and r['played'] in bd and r['ply']==len(h) and r['player']==side and r['arm']==('Q' if q else 'B') and r['lock']==q
        actual=regime if regime is not None and i else policy;pol='MA4' if actual in ('VOTE',*NEW) else actual
        if q:
            if pol in ('FOCUS','EXPAND'):old.old.check_operation(h,r,pol)
            elif pol=='MA4':old.old.old.check_new(h,r,'MA4')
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
                            if e['reached']:rr=old.old.old.old.check_select(h,r,bds,'FREE')
                            rr=dict(rr,early=dict(rr['early'],op=1))
                        a.inspect_early(h,rr,bds,dict(horizon=4),'STOP')
                        a.vote(h,7,rr,True,rr['cap'],rr['original_move'])
                        assert rr['move']==a.v.changed(rr['original_move'],rr['votes'],bds,7)
                else:a.vote(h,7,r,True,cap)
                a.cache_check(h,r)
        else:
            assert not r['partial'] and 'allocation65' not in r;a.vote(h,7,r,False,32);a.cache_check(h,r)
        played=r['move'];cost=0
        if q and actual in NEW:played,cost=check_evidence(r,actual,model)
        elif q and actual=='VOTE' and 'allocation65' in r:played=r['allocation65']['fallback']
        else:assert 'evidence68' not in r
        assert r['played']==played
        tag='Q' if q else 'B'
        for k,f in [('nn','actual_nn'),('logical','nn'),('cpu','cpu_ns'),('wall','wall_ns')]:
            assert type(r[f]) is int and r[f]>=0;ct[tag+k]+=r[f]+(cost if k in ('nn','logical') else 0)
        ct['probe_nn']+=cost;ct[tag+'moves']+=1;ct['moves']+=1;h.append(r['played'])
    aa,bb,w=a.v.replay(h,7);assert h==g['history'] and (w or aa|bb==a.v.G[7][1]) and w==g['winner'] and g['score2']==1+color*w
    assert g['actual_nn']==ct['Qnn']+ct['Bnn'] and g['nn']==ct['Qlogical']+ct['Blogical'] and g['targets']==g['switches']==0 and g['probe_nn']==ct['probe_nn']
    ct.update(games=1,score2=g['score2'],wins=int(g['score2']==2),draws=int(g['score2']==1),losses=int(g['score2']==0),targets=0,switches=0);return dict(ct)

def check_dev(j,z):
    assert set(z['games'])=={'FREE','MA4'};ac={};ref=None;aa=j['incumbent'];bb=j['snapshot']['fallback']
    for reg,gs in z['games'].items():
        assert set(gs)==set(DEV)
        for arm,g in gs.items():
            assert g['policy']==arm and g['regime']==reg;ac[reg,arm]=check_game(g,j['history'],j['color'],arm,reg)
            r=g['rows'][0];assert r['allocation65']==j['snapshot'] and r['partial']['bounds']==j['bounds'] and r['actual_nn']==j['root_nn'] and r['played']==(aa if arm=='MA4' else bb)
            if ref is None:ref=r
            assert old.sem({k:v for k,v in r.items() if k!='played'})==old.sem({k:v for k,v in ref.items() if k!='played'})
    fs,cost=check_observation(ref,z['observation'],'REPLY');a.CT['diagnostic_probe_nn']+=cost
    return ac,dict(id=j['id'],domain=j['domain'],source=j['source'],split=j['split'],family=j['family_id'],labels={k:z['games'][k]['VOTE']['score2']-z['games'][k]['MA4']['score2'] for k in ('FREE','MA4')},features=fs,probe_nn=cost)
def shard(arg):
    mode,meta=arg;a.CT.clear();a.EX.clear();f=T/meta['file'];assert sha(f)==meta['sha256'];pl=read(D/'PLAN.json');ct=Counter();rows=[];model=read(D/'MODELS.json') if mode!='DEV' else None
    def count(c):
        ct['games']+=1;ct['moves']+=c['moves'];ct['physical']+=c['Qnn']+c['Bnn'];ct['logical']+=c['Qlogical']+c['Blogical'];ct['probe_nn']+=c['probe_nn']
    for z in raw(f):
        if mode=='DEV':
            j=z['job'];assert j==pl['roots'][j['id']];ac,x=check_dev(j,z)
            for c in ac.values():count(c)
            ct['roots']+=1;ct['diagnostic_probe_nn']+=x['probe_nn'];rows.append(x)
        else:
            g=z['H4'];j=pl['jobs'][g['job']['id']];seed=g['seed'];color=g['color'];ac={};assert j['panel']==mode
            for arm in ARMS:
                g=z[arm];assert g['job']==j and g['seed']==seed and g['color']==color and g['policy']==arm and g['regime'] is None
                c=check_game(g,j['opening'],color,arm,model=model);ac[arm]=c;count(c)
            ct['episodes']+=1
            rows.append(dict(id=j['id'],seed=seed,color=color,geometry=j['geometry'],arms=ac,pairs={arm:dict(delta2=z[arm]['score2']-z['H4']['score2'],diverged=z[arm]['history']!=z['H4']['history']) for arm in ARMS if arm!='H4'}))
    assert dict(ct)==meta['counts'],(ct,meta['counts'])
    return rows,dict(a.CT),[(list(k),v) for k,v in a.EX.items()]
def main(mode):
    lock=read(T/(mode+'_LOCK.json'));assert lock['plan']==sha(D/'PLAN.json') and lock['source']==sha(D/'games68.py') and lock['eval_source']==sha(D/'eval68.py') and lock['evidence_source']==sha(D/'evidence68.py')
    assert lock['model']==(None if mode=='DEV' else sha(D/'MODELS.json'))
    pl=read(D/'PLAN.json');rr=[];ct=Counter();ex=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        for r,c,xx in pool.map(shard,[(mode,m) for m in lock['files']]):rr+=r;ct.update(c);ex+=xx
    if mode=='DEV':assert sorted(r['id'] for r in rr)==list(range(789))
    else:
        seeds={'MAIN':SEEDS,'ARCHIVE':EXTRA,'NOVEL':NOVEL,'TRANSFER':TRANSFER}[mode]
        assert {(r['id'],r['seed'],r['color']) for r in rr}=={(j['id'],s,c) for j in pl['jobs'] if j['panel']==mode for s in seeds for c in (-1,1)}
        assert len(rr)==(336 if mode=='MAIN' else 72)
    assert ct['cache_physical']+ct['direct_probe_nn']==lock['counts']['physical'] and ct['cache_logical']+ct['direct_probe_nn']==lock['counts']['logical']
    assert ct['diagnostic_probe_nn']==lock['counts'].get('diagnostic_probe_nn',0)
    out=dict(rows=rr,proof=dict(ct),exact=ex,lock_sha256=sha(T/(mode+'_LOCK.json')),counts=lock['counts'])
    with gzip.open(T/(mode+'_AUDIT.json.gz'),'wt',compresslevel=6) as f:json.dump(out,f,allow_nan=False,separators=(',',':'))
    print(mode,'AUDIT',len(rr),dict(ct),flush=True)
if __name__=='__main__':main(sys.argv[1])
