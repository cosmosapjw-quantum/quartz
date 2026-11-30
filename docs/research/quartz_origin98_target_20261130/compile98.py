"""Eliminate observations when both post cells have identical terminal action."""
from paths98 import *
from native98 import NATIVE98
from collect98 import setup
import rap98
def main():
 p,m,rp,hm=setup();z=read(D/'RAPFI_MODEL98.json')['model'];mask=(z['buy_mask'],z['switch_mask'])
 assert mask==(8,194)
 if len(sys.argv)>1 and sys.argv[1]=='red':
  j=next(j for j in p['rapfi'] if j['split']=='DEV');h=j['opening']
  with rap98.old.safe.Server(NATIVE98) as s:
   q=dict(cmd='research_rapfi_k48',history=h,seed=rap98.old.rf.e.seed(j,len(h)),cap=64,horizons=None,lock=True,trace=False,budget88=True,target98=list(mask),target98_direct=True)
   r=s.request(q);assert 'error' not in r,r
  return
 dump(D/'COMPILED98.json',dict(buy_mask=mask[0],switch_mask=mask[1],constant_switch_cells=[k for k in range(4) if mask[0]&(1<<k) and mask[1]&(3<<(2*k))==(3<<(2*k))],source_model=sha(D/'RAPFI_MODEL98.json'),scope='direct variant added before independent arena; same final readout for constant cells, no child eval; no claim about untested models'))
if __name__=='__main__':main()
