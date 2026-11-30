from paths99 import *
import policy98 as pol,fit95 as old,weights95 as mh,weights99 as ww,options95 as op
from data95 import lines
import random,statistics,collections as C
def make_specs(state):
 prev={**read(P95/'FIT95.json')['cv'],**read(P96/'MUTATION96.json')['cv']}
 names=sorted(prev);pop=[prev[a]['genes'] for a in names];fam=sorted(prev[names[0]]['family']);sc={i:[prev[a]['family'][f] for f in fam] for i,a in enumerate(names)}
 bank=state['bank'];tokens=[t for t in mh.TOKENS for _ in range(bank[t])];assert len(tokens)==16384
 seen={tuple(z.values()) for z in read(P98/'FIT98.json')['specs'].values()};specs={};children=[];rng=random.Random(202611309903)
 for i,par in enumerate(('MUT0','MUT1')):
  pg=prev[par]['genes'];ps=prev[par]['spec']
  for it in range(1,30001):
   partner=old._lexicase(pop,sc,rng);genes=old._mutate(old._cross(pg,partner,rng,5),rng,tokens,5)
   sp=old.compile_genes(genes);sp['horizon']='SHORT'
   if sp['gate'] not in ('MEAN','NET_LCB','DIAG_LCB','ENTROPIC'):continue
   keep=(set(sp.values())&set(ps.values())&set(pg)&set(genes))-{'SHORT','ALL'}
   if not keep or tuple(sp.values()) in seen:continue
   a='N'+str(i);seen.add(tuple(sp.values()));specs[a]=sp;children.append(dict(id=a,parent=par,partner=names[pop.index(partner)],genes=genes,spec=sp,inherited=sorted(keep),attempt=it));break
  else:raise RuntimeError('mutation exhausted')
 return specs,children
def main():
 s=read(ww.P);assert s['history'][-1]['stage']=='99:C02'
 i=read(D/'INTAKE99.json');assert sha(RUN/'NN_LABELS99.jsonl.gz')==i['nn'];rows=list(lines(RUN/'NN_LABELS99.jsonl.gz'))
 specs,children=make_specs(s);models={};cv={}
 for a,sp in specs.items():
  f=C.defaultdict(list);out=[]
  for fold in op.folds(rows):
   m=pol.train([r for r in rows if r['family'] not in fold],sp)
   for r in rows:
    if r['family'] in fold:
     z=pol.offline(m,r);f[r['family']].append(z['u']);out.append(z)
  assert len(out)==len(rows);models[a]=pol.train(rows,sp);cv[a]=dict(family={k:statistics.mean(v) for k,v in f.items()},changes=sum(z['changed'] for z in out),dy=sum(z['dy'] for z in out),dc=sum(z['dc'] for z in out))
 dump(D/'MUTATION99.json',dict(children=children,bank=s['bank'],weights=sha(ww.P),cv=cv,scope='old development exposure; no new independent weight credit'))
 dump(D/'NN_MODELS99.json',models)
 print('MUTATION99',children,[(a,statistics.mean(z['family'].values()),z['changes']) for a,z in cv.items()])
if __name__=='__main__':main()
