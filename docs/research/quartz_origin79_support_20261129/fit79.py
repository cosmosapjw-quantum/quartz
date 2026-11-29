"""TRAIN-only fit, CAL-only model selection. TEST labels never enter this module's fit."""
from plan79 import D,T,read,sha
from policy79 import fit,select
import gzip,json,collections,math
def rows(split,loc=T):
 p=read(D/'PLAN79.json');l=read(loc/f'{split}_LOCK.json')
 assert l['plan']==sha(D/'PLAN79.json') and l['runner']==sha(D/'collect79.py') and l['policy']==sha(D/'policy79.py') and l['binary']==p['binary_sha256']
 out=[];seen=set();expected={(j['id'],s) for j in p['jobs'] if j['split']==split for s in p['seeds']}
 for f in l['files']:
  path=loc/f['file'];assert sha(path)==f['sha256']
  with gzip.open(path,'rt') as ff:
   for line in ff:
    x=json.loads(line);key=(x['job']['id'],x['seed']);assert key not in seen and key in expected;seen.add(key)
    if x['eligible']:
     assert set(x['arms'])==set(p['arms']) and 0<=x['bin']<4;out.append(x)
 assert seen==expected and len(out)==l['counts']['eligible']
 return out
def target(ref,i):return [ref['PUCT']['values'][i]['leader'],ref['BAL']['values'][i]['maximum']]
def metrics(xs,mapping):
 assert xs
 q=[(r,r['arms'][mapping[r['bin']]]) for r in xs];n=len(q)
 ds=[[v-b for v,b in zip(target(r['reference'][str(x['chosen'])],1),target(r['reference'][str(r['arms']['C0']['chosen'])],1))] for r,x in q]
 gain=[x['gain'] for _,x in q];nn=[x['result']['actual_nn'] for _,x in q]
 return dict(n=n,gain=sum(gain)/n,leader_gain=sum(d[0] for d in ds)/n,balanced_gain=sum(d[1] for d in ds)/n,physical_nn=sum(nn)/n,extra=sum(x['extra'] for _,x in q)/n,cpu_ms=sum(x['result']['cpu_ns'] for _,x in q)/n/1e6,wall_ms=sum(x['result']['wall_ns'] for _,x in q)/n/1e6,changed=sum(x['changed'] for _,x in q),positive=sum(x>1e-12 for x in gain),negative=sum(x<-1e-12 for x in gain),buy=sum(mapping[r['bin']]!='C0' for r,_ in q),program_counts=dict(collections.Counter(mapping[r['bin']] for r,_ in q)))
def calibrate(train,cal,p):
 tables=fit(train,sorted(p['arms']),p['shrinkage'],p['conditional_shrinkage']);limit=metrics(cal,['U8']*4)['physical_nn'];out={}
 for name,tab in tables.items():
  cand=[]
  for price in [*p['prices'],None]:
   mapping=[select(t,price) for t in tab]
   m=metrics(cal,mapping);cand.append(dict(price=price,mapping=mapping,cal=m,feasible=m['physical_nn']<=limit+1e-12))
  feasible=[x for x in cand if x['feasible']];assert feasible
  best=min(feasible,key=lambda x:(-round(x['cal']['gain'],12),x['cal']['physical_nn'],x['cal']['buy'],tuple(x['mapping']),float('inf') if x['price'] is None else -x['price']))
  out[name]=dict(**best,train=metrics(train,best['mapping']),grid=cand)
 gm=tables['GLOBAL'][0];bestm=min([a for a in p['arms'] if a.startswith('M79_')],key=lambda a:(-round(gm[a][0]-.001*gm[a][1],12),gm[a][1],a))
 return dict(**out,tables=tables,train_bins=dict(collections.Counter(r['bin'] for r in train)),cal_bins=dict(collections.Counter(r['bin'] for r in cal)),u8_ceiling=limit,mutation_selected=bestm,arena_arms=['C0','U8','G0_08','REVIVE_G0_04',bestm,'GLOBAL','DIRECT','FACTOR'])
def main():
 assert not (D/'MODEL79.json').exists()
 p=read(D/'PLAN79.json');train=rows('TRAIN');cal=rows('CAL')
 model=calibrate(train,cal,p);model.update(plan=sha(D/'PLAN79.json'),train_lock=sha(T/'TRAIN_LOCK.json'),cal_lock=sha(T/'CAL_LOCK.json'),fit=sha(D/'fit79.py'),policy=sha(D/'policy79.py'))
 (D/'MODEL79.json').write_text(json.dumps(model,indent=2,sort_keys=True,allow_nan=False)+'\n')
 for name in ('GLOBAL','DIRECT','FACTOR'):
  print(name,model[name]['price'],model[name]['mapping'],'TRAIN',model[name]['train'],'CAL',model[name]['cal'],flush=True)
 print('CAL limit',model['u8_ceiling'],'bins',model['train_bins'],model['cal_bins'],'mutation',model['mutation_selected'],flush=True)
if __name__=='__main__':main()
