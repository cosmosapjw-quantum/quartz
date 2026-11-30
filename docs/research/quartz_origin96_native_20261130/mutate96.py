from paths96 import *
import fit95 as old
import options95 as op
import weights95 as mh
import random,collections as C
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
def main():
 s=read(D/'MATHHARNESS96.json');assert s['history'][-1]['stage']=='96:C02'
 prev=read(P95/'FIT95.json');bank=s['bank'];assert sum(bank.values())==16384
 tokens=[g for g in mh.TOKENS for _ in range(bank[g])]
 names=sorted(prev['cv']);pop=[prev['cv'][a]['genes'] for a in names]
 fam=sorted(prev['cv'][names[0]]['family']);sc={i:[prev['cv'][a]['family'][f] for f in fam] for i,a in enumerate(names)}
 seen={tuple(x['spec'].values()) for x in prev['cv'].values()};rng=random.Random(202611309603)
 children=[]
 # Resurrect effective tokens of the two weakest prior phenotypes; no duplicate phenotype.
 for par in sorted(names,key=lambda a:(prev['cv'][a]['net'],a))[:2]:
  pg=prev['cv'][par]['genes'];ps=prev['cv'][par]['spec']
  for it in range(1,10001):
   partner=old._lexicase(pop,sc,rng);g=old._mutate(old._cross(pg,partner,rng,5),rng,tokens,5)
   spec=old.compile_genes(g);key=tuple(spec.values());keep=set(spec.values())&set(ps.values())&set(pg)&set(g)
   if key not in seen and keep:
    seen.add(key);children.append(dict(id='MUT'+str(len(children)),parent=par,partner=names[pop.index(partner)],genes=g,spec=spec,inherited=sorted(keep),attempt=it));break
  else:raise RuntimeError('mutation exhausted')
 rows=old.getdata();assert len(rows)==967
 with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as ex:res=dict(ex.map(old.cv_job,[(v['id'],v['genes'],rows) for v in children]))
 mods={'M3':read(P95/'ABLATIONS95.json')['M3'],'O02':read(P95/'MODEL95.json')['nn']}
 for z in children:mods[z['id']]=op.fit_model(rows,z['spec'])
 dump(D/'MUTATION96.json',dict(bank=bank,weight_sha256=sha(D/'MATHHARNESS96.json'),parent_fit=sha(P95/'FIT95.json'),children=children,cv=res,scope='same reused development families, novel phenotype comparison but overlapping exposure; do not multiply the old CV credit again; fresh arena will update weights'))
 dump(D/'MODELS96.json',mods)
 print('MUTATION',children,'CV',[(a,x['net'],x['horizons']) for a,x in res.items()],flush=True)
if __name__=='__main__':main()
