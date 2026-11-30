from paths97 import *
from native97 import *
from data95 import lines
def main():
 _,m,rp=old.load();ctx=old.nn_setup();r=next(x for x in lines(RUN/'NNDEV97.jsonl.gz') if x['seed']==101)
 model=read(D/'MODELS97.json')['R0'];ev=old.load_eval(101)
 binary=Path(sys.argv[1]) if len(sys.argv)>1 else NATIVE97
 with Resident97(ev,bin=binary) as s,old.SequentialResident(ev,bin=old.NATIVE) as ref:
  q=s.retain97(r['history'],101,'R0',ctx,model,True);z=reference(ref,r['history'],101,ctx,model)
  assert (q['move'],q['actual_nn'],q['visits'],q['cap'],q['kind'])==(z['move'],z['actual_nn'],z['visits'],z['cap'],z['kind'])
  assert q['cache_receipt']==z['cache_receipt'] and q['prefix87']['trace']==z['prefix87']['trace']
  assert q['options96']['trace']
 print('SMOKE97_OK',q['move'],q['actual_nn'],q['cap'],flush=True)
if __name__=='__main__':main()
