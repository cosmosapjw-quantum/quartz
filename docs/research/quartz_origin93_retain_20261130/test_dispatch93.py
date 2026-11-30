from paths93 import *
from runtime93 import setup,search,load_eval
from common92 import search as ref
from bridge93 import RegistryResident
from policy92 import native_config
import json
ctx=setup();m=read(D/'CANDIDATES93.json');m['old']=read(P92/'CANDIDATES92.json');ev=load_eval(101)
with RegistryResident(ev) as s:
 for a in ('SX1','SX2'):s.model_ids[a]=s.register(native_config(m['old']['candidates'][a]))
 h=[0,8,25,40];nn=0
 for a in ('COMPACT_GEOM','COMPACT_T','KX5','SX1','SX2','S04'):
  x=search(s,h,a,101,ctx,m);y=ref(s,h,a,101,ctx,m['old'])
  assert all(x.get(k)==y.get(k) for k in ('played','actual_nn','cap','cache_receipt','prefix87','seq92_python')),(a,x.get('played'),y.get('played'));nn+=x['actual_nn']+y['actual_nn']
 print('actual control dispatch parity 6',nn,'NN')
