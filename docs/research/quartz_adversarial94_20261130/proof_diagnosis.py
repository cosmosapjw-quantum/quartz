"""Reopen all distinct adverse interval-certified root cases with full receipts.
Independent historical coordinate/forcing verifier checks bounds, not playing quality.
"""
from benchmark import *
from analyze import records
from audit_rapfi83 import a as independent
def main():
 p=validate_plan();z=read(D/'RESULTS.json');losses=[x for x in z['examples'] if x['lane']=='NN' and x['kind']=='root_only_loss']
 group={}
 for x in losses:group.setdefault(tuple(x['history']),[]).append(x)
 ctx=nn_setup();ev=load_eval(41);data=[]
 with SequentialResident(ev,bin=T94/'mcts_frozen93') as s:
  for h,ls in group.items():
   h=list(h)
   r=nn_search(s,h,'NATIVE_GEOM',41,ctx);assert r['actual_nn']==0 and r['kind']=='PARTIAL47' and r['proof']=='INTERVAL'
   bd=independent.replay_proof(h,7,r['partial']);m=r['played'];assert all(x['q_move']==m for x in ls)
   a,b=independent.v.orient(h,7)
   q=r['partial']['cold']['receipt'];a0=bd[m];assert all(a0[0]>=v[1] for a,v in bd.items() if a!=m)
   win=independent.v.after(a,b,m,7,7)
   assert a0!=(1,1) or win
   data.append(dict(history=h,q_move=m,bounds=bd,chosen_bound=a0,verified_forcing_within_7=win,failures=ls,receipt=r['partial'],n=len(ls)))
 assert ev.rows==0
 dump(D/'PROOF_DIAGNOSIS.json',dict(cases=data,unique=len(data),losses=len(losses),nn=0,source=sha(D/'proof_diagnosis.py'),verifier=sha(ROOT/'docs/research/quartz_kinetic43_partial_20261127/k43_audit.py'),scope='reconstructed full receipts from same frozen binary, independent forcing check; optimal action under perfect continuation is not identical to payoff under baseline rollout'))
 print('PROOF_DIAGNOSIS',[(r['failures'][0]['id'],r['chosen_bound'],r['verified_forcing_within_7'],r['n'],[(x['b_move'],r['bounds'][x['b_move']]) for x in r['failures']]) for r in data],flush=True)
if __name__=='__main__':main()
