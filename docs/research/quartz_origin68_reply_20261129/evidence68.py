"""Decision-relevant geometric and actual two-ply NN evidence, no native modifications."""
import math
FULL=(1<<49)-1
WINDOWS=tuple(sum(1<<(7*(r+k*dr)+c+k*dc) for k in range(4))
 for r in range(7) for c in range(7) for dr,dc in ((0,1),(1,0),(1,1),(1,-1))
 if 0<=r+3*dr<7 and 0<=c+3*dc<7)
assert len(WINDOWS)==88 and len(set(WINDOWS))==88
def bits(x):
    out=[]
    while x:
        t=x&-x;out.append(t.bit_length()-1);x^=t
    return out
def board(h):
    assert len(set(h))==len(h) and all(0<=m<49 for m in h)
    return sum(1<<m for m in h[::2]),sum(1<<m for m in h[1::2]),1-2*(len(h)%2)
def won(x):return any(x&w==w for w in WINDOWS)
def legal(a,b):return bits(FULL^(a|b))
def pattern(a,b):
    assert a&b==0
    wins=set();pairs=set()
    for w in WINDOWS:
        if w&b:continue
        e=w&~a
        n=e.bit_count()
        if n==1:wins.add(e.bit_length()-1)
        elif n==2:pairs.add(tuple(bits(e)))
    ne={}
    for i,j in pairs:
        if j not in wins:ne.setdefault(i,set()).add(j)
        if i not in wins:ne.setdefault(j,set()).add(i)
    return dict(wins=sorted(wins),pairs=[list(x) for x in sorted(pairs)],forks=sorted(i for i,v in ne.items() if len(v)>=2 and i not in wins))
def move(a,b,p,m):
    assert 0<=m<49 and not ((a|b)>>m&1)
    return (a|1<<m,b) if p==1 else (a,b|1<<m)
def candidate(h,m):
    a,b,p=board(h);a,b=move(a,b,p,m)
    own,opp=(a,b) if p==1 else (b,a)
    o=pattern(own,opp);v=pattern(opp,own);ls=legal(a,b)
    replies=len(ls) if not o['wins'] else len(set(v['wins'])|(set(o['wins']) if len(o['wins'])==1 else set()))
    return dict(move=m,own=o,opp=v,reply_count=replies,legal_count=len(ls)),(a,b,p)
def choose_reply(legal,prior,oppwins,ownwins):
    if oppwins:return min(oppwins),'WIN'
    if len(ownwins)==1:return ownwins[0],'BLOCK'
    return max(zip(legal,prior),key=lambda z:(z[1],-z[0]))[0],'PRIOR'
def probe(ev,geom,state):
    a,b,p=state;own=a if p==1 else b
    if won(own):return dict(child=1.,after=1.,reply=None,kind='TERMINAL',queries=[])
    if a|b==FULL:return dict(child=0.,after=0.,reply=None,kind='TERMINAL',queries=[])
    ls=legal(a,b);pr,v=ev(a,b,-p,ls);pr=list(map(float,pr));child=-float(v)
    queries=[dict(a=a,b=b,p=-p,legal=ls,prior=pr,value=float(v))]
    m,k=choose_reply(ls,pr,geom['opp']['wins'],geom['own']['wins'])
    aa,bb=move(a,b,-p,m)
    if won(bb if p==1 else aa):after=-1.
    elif aa|bb==FULL:after=0.
    else:
        ll=legal(aa,bb);pp,vv=ev(aa,bb,p,ll);after=float(vv)
        queries.append(dict(a=aa,b=bb,p=p,legal=ll,prior=list(map(float,pp)),value=after))
    return dict(child=child,after=after,reply=m,kind=k,queries=queries)
def q(e,bd):
    n,w,_=e;l,u=bd
    return float(l) if l==u else max(l,min(u,w/n)) if n else None
def old_features(r):
    s=r['allocation65'];a=s['chosen'];b=s['fallback'];bd={m:(l,u) for m,l,u in r['partial']['bounds']}
    es={m:(n,w,p) for m,n,w,p in s['edges']};qa=q(es[a],bd[a]);qb=q(es[b],bd[b])
    va=qa if qa is not None else 0.;vb=qb if qb is not None else 0.
    return a,b,[1.,(vb-va)/2,va,(es[b][0]-es[a][0])/4,es[b][2]-es[a][2],(len(bd)-len(s['safe']))/len(bd),len(r['history'])/49,int(qa is None),int(qb is None)]
def geom_vec(g):
    z=[]
    for key in ('own','opp'):
        for k in ('wins','pairs','forks'):
            n=len(g[key][k]);z.append(n/(n+1))
    return z+[g['reply_count']/max(1,g['legal_count'])]
def reply_vec(p):
    pr=p['queries'][0]['prior'] if p['queries'] else []
    return [p['child'],p['after'],(p['after']-p['child'])/2,max(pr,default=0.),math.fsum(v*v for v in pr),
            int(p['kind']=='WIN'),int(p['kind']=='BLOCK'),int(p['kind']=='TERMINAL')]
def join(x,a,b):return x+a+b+[(v-u)/2 for u,v in zip(a,b)]
def feature_vectors(r,geom=None,probes=None):
    a,b,x=old_features(r);out={'OLD':x}
    if geom is not None:out['GEOM']=join(x,geom_vec(geom[0]),geom_vec(geom[1]))
    if probes is not None:out['REPLY']=join(out['GEOM'],reply_vec(probes[0]),reply_vec(probes[1]))
    assert all(math.isfinite(v) and abs(v)<=1.000000000001 for xx in out.values() for v in xx)
    return out
def observe(ev,r,need='REPLY'):
    a,b,_=old_features(r);assert a!=b
    g=[];pp=[];cost=0
    if need!='OLD':
        for m in (a,b):
            x,state=candidate(r['history'],m);g.append(x)
            if need=='REPLY':
                before=ev.rows;y=probe(ev,x,state);assert ev.rows-before==len(y['queries']);pp.append(y);cost+=len(y['queries'])
    return dict(a=a,b=b,geometry=g if g else None,probes=pp if pp else None,probe_nn=cost,features=feature_vectors(r,g or None,pp or None))
DVAL=(-1.,-.5,.5,1.)
def soft(model,x):
    z=[(v+math.fsum(w*u for w,u in zip(row,x)))/model['temperature'] for v,row in zip(model['offset'],model['coef'])]
    m=max(z);p=[math.exp(v-m) for v in z];s=math.fsum(p);return [v/s for v in p]
def predict(model,x):
    r=soft(model['nonzero'],x)[1];q=soft(model['conditional'],x);gain=r*((q[3]-q[0])+.5*(q[2]-q[1]));return r,q,gain
def choose(a,b,r,q):return b if a!=b and r*((q[3]-q[0])+.5*(q[2]-q[1]))>0 else a
def apply(ev,r,kind,model):
    if 'allocation65' not in r:return r['move'],None
    a,b,x=old_features(r)
    if a==b:return a,dict(a=a,b=b,chosen=a,probe_nn=0,kind=kind,observation=None,r=None,q=None,gain=None)
    z=observe(ev,r,kind);rr,qq,g=predict(model,z['features'][kind]);m=choose(a,b,rr,qq)
    return m,dict(a=a,b=b,chosen=m,probe_nn=z['probe_nn'],kind=kind,observation=z,r=rr,q=qq,gain=g)
