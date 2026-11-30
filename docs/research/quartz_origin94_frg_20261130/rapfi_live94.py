from paths94 import *
from rapfi94 import *
from rapfi88 import search as oldsearch
def main():
 p=setup();ep=next(x for x in e.raw(P88/'RAPFI_TRAIN_0.jsonl.gz') if x['pair']);j=ep['job'];h=ep['pair']['history'];c=ep['color']
 with Server(p['binary']) as s:
  base=dict(cmd='research_rapfi_k48',history=h,seed=942,cap=64,horizons=None,lock=True,trace=False,budget88=True,probe94=True)
  for kw in (dict(cap=80),dict(post93=True),dict(lock=False),dict(horizons=[64]*8)):
   r=s.request(dict(base,**kw));assert 'invalid probe94' in r.get('error',''),r
  lo=search(s,h,j,c,'PROBE_LOW');hi=search(s,h,j,c,'PROBE_ALWAYS');q64=search(s,h,j,c,'Q64');q96=search(s,h,j,c,'Q96')
  assert lo['probe94']['prefix']==hi['probe94']['prefix'];pre=lo['probe94']['prefix']
  assert (pre['visits']>=32 or pre['root_nn']>=32) and pre['visits']<=39
  assert all(lo[k]==q64[k] for k in ('move','nn','visits','votes'))
  for z in (lo,hi,q64,q96):verify(z['receipt'],z['request'],deep=True)
  proof_h=[0,15,1,16,2,17,3,18];proof=search(s,proof_h,j,1,'PROBE_ALWAYS')
  assert proof['probe94'] is None and proof['nn']==0 and proof['move']==4
 with Old(p['old_binary']) as s:
  a=oldsearch(s,h,j,True,64);b=oldsearch(s,h,j,True,96)
  for x,y in ((a,q64),(b,q96)):
   assert all(x[k]==y[k] for k in ('move','nn','visits','votes'))
 z=dict(history=h,seed=e.seed(j,len(h)),prefix_visits=pre['visits'],prefix_nn=pre['root_nn'],stop64=lo['nn'],continue96=hi['nn'],physical=sum(x['nn'] for x in (lo,hi,q64,q96,a,b,proof)),legacy64=q64['move'],legacy96=q96['move'],staged96=hi['move'],staged_fixed96_equal=all(hi[k]==q96[k] for k in ('move','nn','visits','votes')),proof_gate_no_callback=True,guard_cases=4,execution_timing_excludes_audit=True,finite_scope='one actual non-proof NNUE root plus exact winning root; fixed64/96 old/new parity at this fixture',binary=sha(T/'mcts_rapfi94'))
 (D/'RAPFI_LIVE94.json').write_text(json.dumps(z,indent=2)+'\n');print('RAPFI94 LIVE',z,flush=True)
if __name__=='__main__':main()
