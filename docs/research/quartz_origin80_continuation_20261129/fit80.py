from plan80 import D,T,read,sha
from data80 import rows
from policy80 import fit,select
import collections,json,math
def cellkey(name):return 'tact' if name=='TACT' else 'bin'
def metrics(xs,mapping,name='DIRECT'):
 q=[(r,r['arms'][mapping[r[cellkey(name)]]]) for r in xs];n=len(q);assert n
 g=[x['gain'] for _,x in q];pos=[x for x in g if x>0];neg=[-x for x in g if x<0]
 return dict(n=n,gain=sum(g)/n,p_pos=len(pos)/n,p_neg=len(neg)/n,mu_pos=sum(pos)/len(pos) if pos else None,mu_neg=sum(neg)/len(neg) if neg else None,positive_mass=sum(pos)/n,harm_mass=sum(neg)/n,policy4_gain=sum(x['delta'][0] for _,x in q)/n,policy8_gain=sum(x['delta'][1] for _,x in q)/n,disagree=sum(x['delta'][0]!=x['delta'][1] for _,x in q),physical_nn=sum(x['result']['actual_nn'] for _,x in q)/n,extra=sum(x['extra'] for _,x in q)/n,cpu_ms=sum(x['result']['cpu_ns'] for _,x in q)/n/1e6,wall_ms=sum(x['result']['wall_ns'] for _,x in q)/n/1e6,changed=sum(x['changed'] for _,x in q),positive=len(pos),negative=len(neg),buy=sum(mapping[r[cellkey(name)]]!='C0' for r,_ in q),program_counts=dict(collections.Counter(mapping[r[cellkey(name)]] for r,_ in q)))
def calibrate(train,cal,p,arms):
 tables=fit(train,sorted(arms),p['shrinkage'],p['tail_shrinkage'],p['tail_eta']);limit=metrics(cal,['U8']*4)['physical_nn'];out={}
 for name,tab in tables.items():
  cand=[]
  for price in [*p['prices'],None]:
   mapping=[select(t,price) for t in tab];z=metrics(cal,mapping,name)
   cand.append(dict(price=price,mapping=mapping,cal=z,feasible=z['physical_nn']<=limit+1e-12))
  feasible=[x for x in cand if x['feasible']];assert feasible
  best=min(feasible,key=lambda x:(-round(x['cal']['gain'],12),x['cal']['physical_nn'],x['cal']['buy'],tuple(x['mapping']),float('inf') if x['price'] is None else -x['price']))
  out[name]=dict(**best,train=metrics(train,best['mapping'],name),grid=cand)
 gm=tables['GLOBAL'][0];bestm=min([a for a in arms if a.startswith('M80_')],key=lambda a:(-round(gm[a][0]-.01*gm[a][1],12),gm[a][1],a))
 return dict(**out,tables=tables,train_bins=dict(collections.Counter(r['bin'] for r in train)),cal_bins=dict(collections.Counter(r['bin'] for r in cal)),train_tact=dict(collections.Counter(r['tact'] for r in train)),cal_tact=dict(collections.Counter(r['tact'] for r in cal)),u8_ceiling=limit,mutation_selected=bestm,arena_arms=['C0','U8','G0_08','REVIVE_G0_04','M79_1',bestm,'GLOBAL','DIRECT','TAIL','TACT'])
def all_arms(p):
 z=read(D/'GA80.json');assert z['plan']==sha(D/'PLAN80.json') and z['train_lock']==sha(T/'TRAIN_LOCK.json') and z['input_sha256']==sha(D/'GA_INPUT80.json')
 return {**p['arms'],**{c['id']:dict(genes=c['genes'],adaptive=True,mode='ORIGINAL',target=8) for c in z['children']}}
def main():
 assert not (D/'MODEL80.json').exists()
 p=read(D/'PLAN80.json');arms=all_arms(p);train=rows('TRAIN');cal=rows('CAL')
 assert all(set(r['arms'])==set(arms) for r in train+cal)
 z=calibrate(train,cal,p,arms);z.update(plan=sha(D/'PLAN80.json'),ga=sha(D/'GA80.json'),train_lock=sha(T/'TRAIN_LOCK.json'),child_lock=sha(T/'CHILD_LOCK.json'),cal_lock=sha(T/'CAL_LOCK.json'),fit=sha(D/'fit80.py'),policy=sha(D/'policy80.py'))
 (D/'MODEL80.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 for name in ('GLOBAL','DIRECT','TAIL','TACT'):
  print(name,z[name]['price'],z[name]['mapping'],'TRAIN',z[name]['train'],'CAL',z[name]['cal'],flush=True)
 print('CAL limit',z['u8_ceiling'],'info bins',z['train_bins'],z['cal_bins'],'tact bins',z['train_tact'],z['cal_tact'],'mutation',z['mutation_selected'],flush=True)
if __name__=='__main__':main()
