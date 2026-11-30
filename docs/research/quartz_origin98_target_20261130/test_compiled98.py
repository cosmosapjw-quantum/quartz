from paths98 import *
from native98 import *
import rap_compiled98 as rap,rap98 as original
from collect98 import setup
from data95 import lines
def main():
 p,m,rp,hm=setup();mask=read(D/'RAPFI_MODEL98.json')['model'];mask=(mask['buy_mask'],mask['switch_mask'])
 lock=read(D/'TARGETDEV_LOCK98.json');ct={'pairs':0,'direct':0,'calls':0,'saved':0}
 with old.safe.Server(NATIVE98) as ref,old.safe.Server(RUN/'mcts_native98_compiled') as s:
  for f in lock['files']:
   if f['lane']!='RAPFI':continue
   assert sha(RUN/f['file'])==f['sha256']
   for ep in lines(RUN/f['file']):
    j=ep['job']
    for e in ep['exposures']:
     if e['cell']!=3:continue
     h=e['history'];a=original.move(ref,h,j,mask);b=rap.move(s,h,j,mask,True)
     z=a['receipt']['target98'];y=b['receipt']['target98']
     assert z['buy'] and y['direct'] and not y['buy'] and z['rival']==y['rival'] and z['incumbent']==y['incumbent']
     assert a['move']==b['move']==z['rival'] and a['visits']==b['visits'] and a['calls']-b['calls']==z['extra_nn']==6
     assert a['receipt']['result']==b['receipt']['result']
     ct['pairs']+=1;ct['direct']+=1;ct['calls']+=a['calls']+b['calls'];ct['saved']+=6
 assert ct['pairs']>0
 # Direct option without target is explicitly rejected.
 print('COMPILED_PARITY98',ct,flush=True);dump(D/'COMPILED_PARITY98.json',dict(counts=ct,binary=sha(RUN/'mcts_native98_compiled'),reference=sha(NATIVE98),source=sha(Path(__file__))))
if __name__=='__main__':main()
