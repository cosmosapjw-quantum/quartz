from paths96 import *
import live95 as old,fit95
from native96 import *
def smoke(binary):
 p,m,rp=old.load();ctx=old.nn_setup();rows=fit95.getdata();r=next(r for r in rows if r['seed']==101)
 ev=old.load_eval(101);mod=read(D/'MODELS96.json')['M3']
 with Resident96(ev,bin=binary) as s:
  z=s.option96(r['history'],101,'M3',ctx,mod,True)
  ref=old.nn_move(s,r['history'],'OPTIONS',101,ctx,dict(m,nn=mod))
  assert (z['played'],z['actual_nn'],z['cap'])==(ref['move'],ref['calls'],ref['cap'])
  assert z['options96']['trace']
 print('SMOKE_OK',z['played'],z['actual_nn'],z['cap'])
if __name__=='__main__':
 smoke(Path(sys.argv[1]) if len(sys.argv)>1 else NATIVE96)
