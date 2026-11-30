from paths93 import *
from rapfi88 import e,Server as OldServer
import json,gzip,sys
def test(bin):
 e.BIN=Path(bin)
 with OldServer(e.BIN) as s:
  q=dict(cmd='research_rapfi_k48',history=[108,109,110,124,140,139],seed=932,cap=64,horizons=None,lock=True,trace=False,budget88=True,post93=True)
  # invalid cap rejected without evaluator/probe.
  r=s.request(dict(q,cap=80));assert 'invalid post93' in r.get('error',''),r
 print('RAPFI93 guard PASS')
if __name__=='__main__':test(sys.argv[1])
