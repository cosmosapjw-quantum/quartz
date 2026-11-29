from paths88 import D,T,read
from data83 import raw
from action83 import extract
from data88 import historical_stages
from collect88 import inputs,b,load_eval
from bridge88 import PrefixResident
from rescue88 import Trainer,decision,choose,expanded
from audit87 import check_early
def main():
 rawr=next(raw(T/'SMOKE_101_0.jsonl.gz'))['roots'][0]
 r=extract(rawr,88,'HISTORY82');r['stages']=rawr['stages']
 doc,ref,_=inputs();ev=load_eval(r['seed']);tr=Trainer(historical_stages(),doc,ref,b);nn=0
 with PrefixResident(ev,bin=T/'mcts_demo') as s:
  for support,gate,target in [('FROZEN','CAT','SEQ'),('FROZEN','GAUSS','DIRECT'),('EXPAND','DOWN','DIRECT'),('FIXED','CAT','DIRECT')]:
   sp=dict(support=support,gate=gate,target=target,cell='GEO');m=tr.build([r],sp)
   k,a=choose(m,r,sp,doc,ref,b);rows=[]
   def cb(snap):
    go,mv,p=decision(m,snap,r['seed'],sp,doc,ref,b);rows.append((snap['k'],go,mv));return go,mv
   z,dd=s.early(r['history'],cb);assert z['cap']==k and z['move']==a and z['actual_nn']==r['stages'][str(k)]['physical'];check_early(z,r['history']);nn+=z['actual_nn'];print(support,gate,target,'stage',k,'action',a,'nn',z['actual_nn'])
 assert nn==ev.rows
 print('LIVE actual evaluator',nn,'calls PASS; smoke model only')
if __name__=='__main__':main()
