from paths82 import D,T,read,sha
from data82 import labels,historical
from policy82 import fit,select,accept,priced,PREFIX
import json,collections,math
NAMES=('FULL','RISK','PAYOFF','PREFIX_ONLY')
def evaluate(xs,policy,fixed=None):
 d=[];f=[];c=[];y=[];u=[];names=collections.Counter()
 for r in xs:
  bi=r['bin'];a=fixed or policy['mapping'][bi];z=r['arms'][a];use=(z[0]!=0) if fixed is not None else accept(policy,bi,a,z[0])
  d.append(z[1][0] if use else 0);f.append(z[2][0] if use else 0);c.append(z[3]);y.append(z[0]);u.append(use);names[a]+=1
 n=len(xs);return dict(n=n,gain=sum(d)/n,future_delta=sum(f)/n,root_extra=sum(c)/n,full_cost_delta=(sum(c)+sum(f))/n,net01=sum(priced(x,z,r,.01,True) for x,z,r in zip(d,f,c))/n,physical_nn=sum(r['base_nn']+e for r,e in zip(xs,c))/n,positive=sum(x>0 for x in d),negative=sum(x<0 for x in d),changed=sum(v!=0 for v in y),accepted=sum(u),buy=sum(k!='C0' for k in names for _ in range(names[k])),program_counts=dict(names))
def calibrate(hist,tr,ca,p):
 allrows=hist+tr;limit=evaluate(ca,{},'U8')['physical_nn'];out={}
 for name in NAMES:
  opts=[];k=2 if name=='RISK' else 0
  for pr in p['prices']:
   arms={a:p['arms'][a] for a in (['C0',*PREFIX] if name=='PREFIX_ONLY' else p['arms'])}
   table=fit(allrows,arms,pr,name=='PAYOFF');mapping=[select(q,pr,k) for q in table]
   z=dict(price=pr,k=k,posterior=table,mapping=mapping);m=evaluate(ca,z)
   opts.append((z,m,m['physical_nn']<=limit+1e-12 and m['gain']>=0))
  abstain=dict(price=.01,k=k,posterior=[{}]*4,mapping=['C0']*4);opts.append((abstain,evaluate(ca,abstain),True))
  z,m,_=min((x for x in opts if x[2]),key=lambda x:(-round(x[1]['net01'],12),x[1]['physical_nn'],x[1]['buy'],tuple(x[0]['mapping'])))
  out[name]=dict(**z,cal=m,train=evaluate(tr,z),grid=[dict(price=a['price'],mapping=a['mapping'],metrics=b,feasible=c) for a,b,c in opts])
 best=min((a for a in p['arms'] if a.startswith('M82_')),key=lambda a:(-evaluate(tr,{},a)['net01'],a))
 out.update(history_n=len(hist),train_n=len(tr),cal_n=len(ca),limit=limit,mutation_selected=best,arena_arms=['C0','U8','M81_5',*PREFIX,best,*NAMES])
 return out
def main():
 p=read(D/'PLAN82.json');hist=historical();tr=labels('TRAIN');ca=labels('CAL');z=calibrate(hist,tr,ca,p)
 z.update(plan=sha(D/'PLAN82.json'),history=sha(D/'HIST82.json.gz'),train_lock=sha(T/'TRAIN_LOCK.json'),cal_lock=sha(T/'CAL_LOCK.json'),fit=sha(D/'fit82.py'),policy=sha(D/'policy82.py'))
 (D/'MODEL82.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 for a in NAMES:print(a,z[a]['price'],z[a]['mapping'],'TRAIN',z[a]['train'],'CAL',z[a]['cal'],flush=True)
 print('TRAIN/CAL',len(tr),len(ca),'limit',z['limit'],'child',z['mutation_selected'],flush=True)
if __name__=='__main__':main()
