from paths98 import *
from native98 import *
from data95 import lines
def main():
 _,m,rp=old.load();p=read(D/'PLAN98.json');ctx=old.nn_setup()
 if sys.argv[1]=='rapfi':
  j=next(j for j in p['rapfi'] if j['split']=='DEV');h=j['opening'];bin=Path(sys.argv[2])
  with old.safe.Server(bin) as s:
   q=dict(cmd='research_rapfi_k48',history=h,seed=old.rf.e.seed(j,len(h)),cap=64,horizons=None,lock=True,trace=False,budget88=True,target98=[15,170])
   r=s.request(q);assert 'error' not in r,r
   assert 'target98' in r,r
   z=r['target98'];assert z['buy'] and r['physical_nn']==r['NN_calls']+z['extra_nn'] and z['extra_nn']<=6
   print('RAPFI_SMOKE',r['best'],r['NN_calls'],z['extra_nn'],z['rival'],z['switched'])
 else:
  r=next(x for x in lines(RUN/'NN98.jsonl.gz') if x['seed']==101 and x['challenger'] is not None);h=r['history'];ev=old.load_eval(101);model=read(D/'MODELS98.json')['C0']
  with Resident98(ev,bin=Path(sys.argv[2])) as s,old.SequentialResident(ev,bin=old.NATIVE) as ref:
   q=s.challenge98(h,101,'C0',ctx,model,True);z=reference(ref,h,101,ctx,model)
   assert all(q[k]==z[k] for k in ('move','actual_nn','visits','cap','kind','cache_receipt'))
   assert q['prefix87']['trace']==z['prefix87']['trace'] and q['prefix87']['chosen']==z['prefix87']['chosen']
   assert q['prefix87']['paths']==z['prefix87']['trace'][-1]['paths']
   assert q['options96']['trace']
   print('NN_SMOKE',q['move'],q['actual_nn'],q['cap'])
if __name__=='__main__':main()
