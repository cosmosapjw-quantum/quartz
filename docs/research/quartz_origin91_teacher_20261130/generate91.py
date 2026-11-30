"""Reproduce frozen FULL_G coefficient byte identity without rewriting production source."""
from paths91 import *
from hashlib import sha256
def generate():
 m=read(P89/'MODEL89.json');g=m['grammars'][m['aliases']['FULL_G']]
 assert g['spec']==dict(cell='GLOBAL',gate='GAUSS',mode='FULL')
 s='// Generated from frozen Origin89 FULL_G posterior means.\n'
 for k in (0,1,2):
  z=g['model'].get(str(k))
  if z:
   assert z['scale']==[1,16] and len(z['M'])==43
   s+=f'pub const T{k}:Option<[[f64;2];43]>=Some([\n'+''.join(f'    [{a:.17e},{b:.17e}],\n' for a,b in z['M'])+']);\n'
  else:s+=f'pub const T{k}:Option<[[f64;2];43]>=None;\n'
 p=ROOT/'src/mcts_server/teacher91_coeff.rs'
 assert p.read_bytes()==s.encode()
 print('generated coeff byte identity',sha256(s.encode()).hexdigest(),'source',sha(P89/'MODEL89.json'))
if __name__=='__main__':generate()
