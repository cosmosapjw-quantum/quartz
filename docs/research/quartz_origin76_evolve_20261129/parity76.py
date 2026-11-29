from plan76 import D,P,T,ALL,read,sha
from eval76 import Resident,OldResident,load_eval
from budget76 import c0,config,choose
import json
def sem(v):
 if isinstance(v,dict):return {k:sem(x) for k,x in v.items() if not k.endswith('_ns')}
 if isinstance(v,list):return [sem(x) for x in v]
 return v
def main():
 p=read(D/'PLAN.json');oldp=read(P/'PLAN.json');doc=read(P/'MODEL.json')['O73'];ref=read(D/'REFERENCE.json')['features'];ct={'old_baseline':0,'prefix':0,'certificate':0}
 for seed in ALL:
  ev=load_eval(seed);h=next(j['history'] for j in oldp['roots'] if j['seed']==seed)
  with Resident(ev,bin=T/'mcts_demo') as new,OldResident(ev,bin=p['old_binary']) as old:
   a=new.search(h,False);b=old.search(h,False);assert sem(a)==sem(b);ct['old_baseline']+=1
   x,c=new.resident(h,lambda p:choose(p,doc,ref,config((),4,False),.5));y,_=old.resident(h,lambda p:dict(op=0))
   assert x['allocation65']==y['allocation65'] and x['cache_receipt']==y['cache_receipt']
   assert dict(x['resident76']['prefix'],type='origin75_prefix')==y['resident75']['prefix'] and x['resident76']['paths']==y['typed75']['paths']
   assert c['anchor']==c0(y['resident75']['prefix'],doc)['chosen'];ct['prefix']+=1
   hh=[0,8,1,9,2,16];x,c=new.resident(hh,lambda p:(_ for _ in ()).throw(AssertionError('certificate bypass')));y,b=old.resident(hh,lambda p:(_ for _ in ()).throw(AssertionError('certificate bypass')))
   assert c is None and b is None and x['move']==y['move'] and x['actual_nn']==y['actual_nn']==0;ct['certificate']+=1
 for m in p['models'].values():assert sha(m['path'])==m['sha256']
 o=dict(counts=ct,models=16,old_binary=p['old_binary_sha256'],new_binary=sha(T/'mcts_demo'))
 (T/'PARITY.json').write_text(json.dumps(o,sort_keys=True,indent=2)+'\n');print(o)
if __name__=='__main__':main()
