from paths99 import *
from resident99 import verify_rap
from data95 import lines
from intake97 import rap_cont
import weights99 as ww,collections as C,statistics as S,math
PRICE=.002
def gain(r,mode):
 z=r['arms'][str(mode)]['receipt']['resident99']
 return (r['labels']['dy']-PRICE*r['labels']['df'])*int(z['played']==z['rival'])-PRICE*z['extra']
def main():
 l=read(D/'DEV99_LOCK.json');assert l['source']==sha(D/'dev99.py')
 a=read(RUN/'RAP_LABELS99.json');assert sha(RUN/'RAP_LABELS99.json')==read(D/'INTAKE99.json')['rap']
 old=[];fresh=[]
 for f in l['files']:
  p=RUN/f['file'];assert sha(p)==f['sha256']
  for r in lines(p):
   for k,v in r['arms'].items():verify_rap(v['receipt'],v['request'])
   if r['kind']=='fresh':
    z=r['arms']['1']['receipt']['resident99']
    rap_cont(r['cont0'],r['history'],z['incumbent'],r['color']);rap_cont(r['cont1'],r['history'],z['rival'],r['color'])
    assert r['labels']==dict(dy=r['cont1']['payoff']-r['cont0']['payoff'],df=r['cont1']['actor_nn']-r['cont0']['actor_nn']);fresh.append(r)
   else:old.append(r)
 assert len(old)==105 and len(fresh)==16
 e={(r['job']['family'],r['color'],tuple(r['history'])):r for r in a['rows']}
 for r in old:
  x=e.pop((r['job']['family'],r['color'],tuple(r['history'])))
  assert r['labels']==dict(dy=x['dy'],df=x['df']) and r['prob']==x['prob']
 assert not e and not {r['job']['family'] for r in old}&{r['job']['family'] for r in fresh}
 fam=sorted(a['exposures']);n=a['exposures']
 cell=lambda r:r['arms']['1']['receipt']['resident99']['cell']
 def fit(rows,mode):
  vals={}
  for c in range(4):
   z=[r for r in rows if cell(r)==c];w=[1/(n[r['job']['family']]*r['prob']) for r in z]
   count=len({r['job']['family'] for r in z})
   mu=sum(v*gain(r,mode) for v,r in zip(w,z))/(1+sum(w))
   vals[str(c)]=dict(mean=mu,mass=sum(w),families=count,buy=count>=3 and mu>0)
  return dict(mode=mode,cells=vals,mask=sum(1<<int(c) for c,v in vals.items() if v['buy']))
 def value(r,m):return gain(r,m['mode']) if m['mask']&(1<<cell(r)) else 0.
 cv={}
 for mode in (1,3):
  vals={}
  for i in range(3):
   f=set(fam[i::3]);m=fit([r for r in old if r['job']['family'] not in f],mode)
   for family in f:vals[family]=sum(value(r,m)/(n[family]*r['prob']) for r in old if r['job']['family']==family)
  cv[str(mode)]=dict(mean=S.mean(vals.values()),family=vals)
 mode=max((1,3),key=lambda k:(cv[str(k)]['mean'],-k));model=fit(old,mode)
 fs=C.defaultdict(lambda:C.defaultdict(list))
 for r in fresh:
  f=r['job']['family']
  for a,v in [('STOP',0.),('INC',gain(r,1)),('POOL',gain(r,2)),('GUARD',gain(r,3)),('LEARN',value(r,model))]:fs[f][a].append(v)
 fd={f:{a:S.mean(v) for a,v in r.items()} for f,r in fs.items()}
 means={a:S.mean(r[a] for r in fd.values()) for a in next(iter(fd.values()))}
 state=read(ww.P);eid='99:resident_first_dev:'+sha(D/'DEV99_LOCK.json');assert eid not in state['origin99_updates']
 prior=state['rapfi_target_proposal']['credits'];prior_mass={'STOP':prior['STOP']['mass'],'INC':prior['ALWAYS']['mass'],'GUARD':prior['ALWAYS']['mass'],'LEARN':prior['LEARN']['mass']}
 credits={}
 # Pool is a costly twin of guarded readout, excluded from scientific proposal credit.
 for a,pm in prior_mass.items():
  v=[r[a]-S.mean(r[b] for b in prior_mass if b!=a) for r in fd.values()];mu=S.mean(v);nn=len(v)
  credits[a]=dict(mean=mu,families=nn,prior_mass=pm,mass=pm*math.exp(max(-1,min(1,mu*nn/(nn+8)/.05))))
 total=sum(z['mass'] for z in credits.values());state['rapfi_resident_proposal']=dict(evidence=eid,credits=credits,probabilities={a:v['mass']/total for a,v in credits.items()},scope='new first eligible paired DEV, not natural occupancy; pooled twin excluded');state['origin99_updates'].append(eid);ww.save(state)
 dump(D/'RAP_MODEL99.json',dict(model=model,old_cv=cv,fresh_means=means,fresh_family=fd,counts=l['counts'],lock=sha(D/'DEV99_LOCK.json'),scope='old family OOF fit using known exposure propensity; new first-eligible DEV separately evaluated, not refit. Bayesian zero pseudo-family shrink, not IID leaf posterior'))
 print('RES_MODEL99',model,'OOF',[(k,v['mean']) for k,v in cv.items()],'FRESH',means,'WEIGHTS',state['rapfi_resident_proposal']['probabilities'],flush=True)
if __name__=='__main__':main()
