"""Action-level observable extraction; only prefix or already purchased U8 evidence."""
import math,collections
def pool(pre,anchor,kind='UNION'):
 es={m:(n,w,p) for m,n,w,p in pre['edges'] if m in pre['safe']};g=dict(pre['geometry'])
 assert anchor in es
 visited={m for m in es if es[m][0]>0}
 prior=set(sorted(es,key=lambda m:(-es[m][2],m))[:3])
 geom=set(sorted(es,key=lambda m:(-sum(g[m][:6]),-es[m][2],m))[:2])
 sets={'VISIT':visited,'PRIOR':prior,'GEOMPOOL':geom,'UNION':visited|prior|geom}
 return sorted(sets[kind]|{anchor})
def snapshot(pre,result=None):
 return pre if result is None else dict(pre,edges=result['allocation65']['edges'])
def feature(pre,base,a,seed,stage):
 es={m:(n,w,p) for m,n,w,p in pre['edges'] if m in pre['safe']};bd={m:(l,u) for m,l,u in pre['bounds']};geo=dict(pre['geometry']);a0=base['anchor'];assert a in es and a0 in es
 total=max(1,sum(x[0] for x in es.values()));ps=max(1e-12,sum(x[2] for x in es.values()))
 def x(m):
  n,w,p=es[m];l,u=bd[m];q=max(l,min(u,w/n if n else 0.));g=geo[m]
  return [n/total,int(n>0),q,p/ps,l,u,math.log(max(1e-8,p/ps))/12,math.sqrt(max(0,p/ps)),*(v/(1+abs(v)) for v in g[:6])]
 z=x(a);z0=x(a0);delta=[v-u for v,u in zip(z,z0)]
 # Relative features, plus signed local effects; anchor is handled exactly outside the model.
 info=[base['features'][k] for k in ('JSD','SUSC','GAP','PREC')]
 core=[1.,len(pre['history'])/49,len(es)/49,stage,*delta[:8],z[1],z[2],z[3],z0[1],z0[2],z0[3]]
 # Candidate information mismatch, context interactions and geometry.
 inf=[*info,delta[0]*info[0],delta[2]*info[1],delta[3]*info[0],delta[0]-delta[3]]
 ge=delta[8:]+z[8:]
 se=[float(seed==41),float(seed==211),delta[2]*float(seed==41),delta[2]*float(seed==211)]
 return {'CORE':core,'INFO':inf,'GEOMETRY':ge,'SEED':se}
def value(cont,a,a0,mode='C0'):
 z=cont[str(a)][mode];b=cont[str(a0)][mode]
 return [z['payoff']-b['payoff'],sum(r['nn'] for r in z['rows'] if r['role']=='Q')-sum(r['nn'] for r in b['rows'] if r['role']=='Q')]
def extract(r,origin,regime):
 base=r['arms']['C0']['decision'];pre=r['prefix'];a0=base['anchor'];cont=r['continuations'];post=snapshot(pre,r['arms']['U8']['result'])
 assert r['arms']['C0']['chosen']==a0
 h=r['history'];board=(tuple(sorted(h[::2])),tuple(sorted(h[1::2])))
 labels={str(a):dict(z=value(cont,a,a0),sensitivity=value(cont,a,a0,'U8'),features=[feature(pre,base,a,r['seed'],0),feature(post,base,a,r['seed'],1)]) for a in map(int,cont) if a!=a0}
 return dict(origin=origin,regime=regime,family=f"{origin}:{r['job']['id']}",seed=r['seed'],geometry=r['job']['geometry'],history=h,board=board,anchor=a0,labels=labels,pre=pre,post=post,base=base,root_nn=r['arms']['C0']['result']['actual_nn'],paid_extra=r['arms']['U8']['result']['actual_nn']-r['arms']['C0']['result']['actual_nn'],programs={a:[x['chosen'],x['result']['actual_nn']] for a,x in r['arms'].items()})
