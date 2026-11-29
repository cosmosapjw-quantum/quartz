from plan81 import D,T,read,sha
from data81 import rows
from policy81 import fit,choose,decide_accept,gain
import collections,json
NAMES=('PRE','MEAN','RISK')
def describe(xs,name,model,mapping):
 n=len(xs);assert n
 out=[];used=collections.Counter()
 for r in xs:
  b=r['bin'];arm=mapping[b];x=r['arms'][arm];y=x['evidence'];use=decide_accept(model,name,b,arm,y);a=x if use else r['arms']['C0'];used[arm]+=1
  out.append((x,a,use,arm))
 d=[a['delta'][0] for x,a,u,g in out];d8=[a['delta'][1] for x,a,u,g in out]
 return dict(n=n,gain=sum(d)/n,sensitivity_gain=sum(d8)/n,positive=sum(v>0 for v in d),negative=sum(v<0 for v in d),proposals=sum(x['changed'] for x,a,u,g in out),accepted=sum(u for x,a,u,g in out),buy=sum(g!='C0' for x,a,u,g in out),physical_nn=sum(x['result']['actual_nn'] for x,a,u,g in out)/n,extra=sum(x['extra'] for x,a,u,g in out)/n,program_counts=dict(used),cpu_ms=sum(x['result']['cpu_ns'] for x,a,u,g in out)/n/1e6,wall_ms=sum(x['result']['wall_ns'] for x,a,u,g in out)/n/1e6)
def calibrate(tr,ca,p):
 posterior=fit(tr,p['arms']);z=dict(posterior=posterior,k=p['posterior_k']);limit=describe(ca,'PRE',z,['U8']*4)['physical_nn']
 for name in NAMES:
  cand=[]
  for pr in p['prices']+[None]:
   mapping=[choose(q,pr,name,z['k']) for q in posterior];m=describe(ca,name,z,mapping)
   cand.append(dict(price=pr,mapping=mapping,cal=m,feasible=m['physical_nn']<=limit+1e-12))
  best=min((x for x in cand if x['feasible']),key=lambda x:(-x['cal']['gain'],x['cal']['physical_nn'],x['cal']['buy'],tuple(x['mapping']),float('inf') if x['price'] is None else -x['price']))
  z[name]=dict(**best,train=describe(tr,name,z,best['mapping']),grid=cand)
 best=min((a for a in p['arms'] if a.startswith('M81_')),key=lambda a:(-sum(r['arms'][a]['delta'][0]-.01*r['arms'][a]['extra'] for r in tr),a))
 z.update(u8_ceiling=limit,train_bins=dict(collections.Counter(r['bin'] for r in tr)),cal_bins=dict(collections.Counter(r['bin'] for r in ca)),mutation_selected=best,arena_arms=['C0','U8','M80_1','F000','F110','F111',best,'PRE','MEAN','RISK','GATE_U8','GATE_F111'])
 return z
def main():
 p=read(D/'PLAN81.json');tr=rows('TRAIN');ca=rows('CAL');z=calibrate(tr,ca,p)
 z.update(plan=sha(D/'PLAN81.json'),train_lock=sha(T/'TRAIN_LOCK.json'),cal_lock=sha(T/'CAL_LOCK.json'),fit=sha(D/'fit81.py'),policy=sha(D/'policy81.py'))
 (D/'MODEL81.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 for name in NAMES:
  print(name,'price',z[name]['price'],'mapping',z[name]['mapping'],'TRAIN',z[name]['train'],'CAL',z[name]['cal'],flush=True)
 print('CAL limit',z['u8_ceiling'],'bins',z['train_bins'],z['cal_bins'],'mutation',z['mutation_selected'],flush=True)
 for name,arm in [('GATE_U8','U8'),('GATE_F111','F111')]:
  print(name,'CAL',describe(ca,'MEAN',z,[arm]*4),flush=True)
if __name__=='__main__':main()
