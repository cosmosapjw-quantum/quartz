from paths97 import *
import policy97 as pol,weights95 as mh,weights97 as ww,fit95 as old
from data95 import lines
import random,collections as C,statistics
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
def load():
 l=read(D/'INTAKE97.json');assert sha(RUN/'HIST97.jsonl.gz')==l['hist'] and sha(RUN/'NNDEV97.jsonl.gz')==l['nn']
 return list(lines(RUN/'HIST97.jsonl.gz')),list(lines(RUN/'NNDEV97.jsonl.gz'))
def make_specs(state):
 prev=read(P95/'FIT95.json')['cv'];mut=read(P96/'MUTATION96.json')
 prev={**prev,**mut['cv']}
 names=sorted(prev);pop=[prev[a]['genes'] for a in names];fam=sorted(prev[names[0]]['family']);sc={i:[prev[a]['family'][f] for f in fam] for i,a in enumerate(names)}
 bank=state['bank'];tokens=[t for t in mh.TOKENS for _ in range(bank[t])];assert len(tokens)==16384
 specs={'R0':dict(features='CORE',gate='MEAN',horizon='SHORT'),'R1':dict(features='INTERACTION',gate='MEAN',horizon='SHORT')}
 children=[];rng=random.Random(202611309704)
 for i,par in enumerate(('MUT0','MUT1')):
  # Parent has actual prior-cycle negative development outcome; retain its effective feature or risk gene.
  pg=prev[par]['genes'];ps=prev[par]['spec']
  for it in range(1,20001):
   partner=old._lexicase(pop,sc,rng);genes=old._mutate(old._cross(pg,partner,rng,5),rng,tokens,5)
   sp=old.compile_genes(genes);sp['horizon']='SHORT'
   if sp['gate'] not in ('MEAN','NET_LCB','DIAG_LCB','ENTROPIC'):continue
   keep=set(sp.values())&set(ps.values())&set(pg)&set(genes)-{'SHORT','ALL'}
   if not keep or sp in specs.values():continue
   a='R'+str(i+2);specs[a]=sp;children.append(dict(id=a,parent=par,partner=names[pop.index(partner)],genes=genes,spec=sp,inherited=sorted(keep),attempt=it));break
  else:raise RuntimeError('no mutation')
 return specs,children
def worker(arg):
 a,sp,hist,dev,tax=arg;m=pol.fit(hist,sp,tax)
 out=[pol.offline(m,r) for r in dev];f=C.defaultdict(list)
 for r,z in zip(dev,out):f[r['family']].append(z['u'])
 fam={k:statistics.mean(v) for k,v in f.items()}
 sm=dict(family=fam,mean=statistics.mean(fam.values()),conditional_rows=len(out),buys=sum(z['k'] for z in out),changed=sum(z['changed'] for z in out),payoff_delta=sum(z['delta_y'] for z in out),calls_delta=sum(z['delta_calls'] for z in out),time_priced_mean=statistics.mean(z['u_time'] for z in out),decisions=out)
 # Fresh development evaluation is recorded before refitting pooled rows.
 return a,sm,pol.fit(hist+dev,sp,tax)
def main():
 state=read(ww.P);assert state['history'][-1]['stage']=='97:C02'
 spec,children=make_specs(state);hist,dev=load();tax=read(D/'PLAN97.json')['time_price']*read(D/'DEVTIME97.json')['median_delta_ms']
 with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as ex:res=list(ex.map(worker,[(a,sp,hist,dev,tax) for a,sp in spec.items()]))
 cv={a:z for a,z,m in res};mods={a:m for a,z,m in res}
 credit={};fam=sorted(cv['R0']['family'])
 for t in mh.TOKENS:
  yes=[a for a,s in spec.items() if t in s.values()];no=[a for a in spec if a not in yes]
  if not yes or not no:continue
  d=[statistics.mean(cv[a]['family'][f] for a in yes)-statistics.mean(cv[a]['family'][f] for a in no) for f in fam]
  credit[t]=dict(mean=statistics.mean(d),families=len(d),yes=yes,no=no,scope='fresh DEV eligible-root conditional contrast under fixed GEOM continuation')
 eid='97:nn_fresh_dev:'+sha(D/'INTAKE97.json');ww.update(eid,credit)
 dump(D/'FIT97.json',dict(specs=spec,children=children,bank=state['bank'],weight_sha_before=sha_from_git(),cv=cv,credit=credit,time_tax=tax,scope='fit old eligible 911 rows, evaluate 90 new DEV rows / 15 eligible families before pooled refit; no repeated old CV credit; arena untouched'))
 dump(D/'MODELS97.json',mods)
 print('FIT97',children,[(a,z['mean'],z['buys'],z['changed'],z['payoff_delta'],z['calls_delta']) for a,z in cv.items()],'tax',tax,'bank',read(ww.P)['bank'],flush=True)
def sha_from_git():
 import subprocess
 return hashlib.sha256(subprocess.check_output(['git','show','HEAD:'+str(ww.P.relative_to(ROOT))],cwd=ROOT)).hexdigest()
if __name__=='__main__':main()
