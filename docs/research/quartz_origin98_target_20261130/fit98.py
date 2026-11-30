from paths98 import *
import policy98 as pol,weights98 as ww,weights95 as mh,fit95 as old,options95 as op
from data95 import lines
import random,statistics,collections as C,subprocess
def make_specs(state):
 prev={**read(P95/'FIT95.json')['cv'],**read(P96/'MUTATION96.json')['cv']}
 names=sorted(prev);pop=[prev[a]['genes'] for a in names];fam=sorted(prev[names[0]]['family']);sc={i:[prev[a]['family'][f] for f in fam] for i,a in enumerate(names)}
 bank=state['bank'];tokens=[t for t in mh.TOKENS for _ in range(bank[t])];assert len(tokens)==16384
 specs={'C0':dict(features='FISH',gate='MEAN',horizon='SHORT'),'C1':dict(features='INTERACTION',gate='MEAN',horizon='SHORT')}
 children=[];rng=random.Random(202611309803)
 for i,par in enumerate(('MUT0','MUT1')):
  pg=prev[par]['genes'];ps=prev[par]['spec']
  for it in range(1,20001):
   partner=old._lexicase(pop,sc,rng);genes=old._mutate(old._cross(pg,partner,rng,5),rng,tokens,5)
   sp=old.compile_genes(genes);sp['horizon']='SHORT'
   if sp['gate'] not in ('MEAN','NET_LCB','DIAG_LCB','ENTROPIC'):continue
   keep=set(sp.values())&set(ps.values())&set(pg)&set(genes)-{'SHORT','ALL'}
   if not keep or sp in specs.values():continue
   a='C'+str(i+2);specs[a]=sp;children.append(dict(id=a,parent=par,partner=names[pop.index(partner)],genes=genes,spec=sp,inherited=sorted(keep),attempt=it));break
  else:raise RuntimeError('no mutation')
 return specs,children
def main():
 s=read(ww.P);assert s['history'][-1]['stage']=='98:C02'
 i=read(D/'INTAKE98.json');assert sha(RUN/'NN98.jsonl.gz')==i['nn_data'];rows=list(lines(RUN/'NN98.jsonl.gz'))
 specs,children=make_specs(s);res={};models={}
 for name,sp in specs.items():
  out=[];f=C.defaultdict(list)
  for fold in op.folds(rows):
   tr=[r for r in rows if r['family'] not in fold];te=[r for r in rows if r['family'] in fold];m=pol.train(tr,sp)
   for r in te:
    z=pol.offline(m,r);out.append(z);f[r['family']].append(z['u'])
  assert len(out)==len(rows)
  fs={k:statistics.mean(v) for k,v in f.items()}
  res[name]=dict(family=fs,net=statistics.mean(fs.values()),changes=sum(z['changed'] for z in out),dy=sum(z['dy'] for z in out),dc=sum(z['dc'] for z in out))
  models[name]=pol.train(rows,sp)
 # All actual root contrasts across distinct specs, not pooled with prior occupancy.
 fam=sorted(res['C0']['family']);credit={}
 for t in mh.TOKENS:
  yes=[a for a,z in specs.items() if t in z.values()];no=[a for a in specs if a not in yes]
  if not yes or not no:continue
  d=[statistics.mean(res[a]['family'][f] for a in yes)-statistics.mean(res[a]['family'][f] for a in no) for f in fam]
  credit[t]=dict(mean=statistics.mean(d),families=len(d),yes=yes,no=no,scope='fresh DEV grouped OOF challenger utility; no prior label transfer')
 eid='98:nn_challenger_oof:'+sha(D/'INTAKE98.json');ww.update(eid,credit)
 # The relabel changes estimand on reused exposures: keep separate corrective record, not duplicate independent credit.
 w=read(ww.P);w['rapfi_continuation_alignment']=dict(source=sha(D/'INTAKE98.json'),q96=i['align_mean96'],q64=i['align_mean64'],scope='same exposure re-label, not independent proposal evidence')
 ww.save(w)
 dump(D/'FIT98.json',dict(specs=specs,children=children,bank=s['bank'],weight_sha_before=hashlib.sha256(subprocess.check_output(['git','show','HEAD:'+str(ww.P.relative_to(ROOT))],cwd=ROOT)).hexdigest(),cv=res,credit=credit,scope='fresh DEV family-crossfit; old data supplies actual mutation bank, not mismatched challenger labels'))
 dump(D/'MODELS98.json',models)
 print('FIT98',children,[(a,z['net'],z['changes'],z['dy'],z['dc']) for a,z in res.items()],'bank',read(ww.P)['bank'])
if __name__=='__main__':main()
