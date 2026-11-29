from paths86 import D,ROOT,read
from data86 import labels
from stop86 import flatten,weights,utility,xvec
import numpy as np,json,collections as C
def main():
 out={}
 spec=dict(groups=['CORE','INFO','GEOMETRY','SEED'],sensor='ALL',risk='MEAN',op='KG')
 for sp in ('TRAIN','CAL','TEST'):
  rs=labels(sp,D);pp=flatten(rs);w=np.array(weights(pp));z=np.array([r['z'] for r in pp]);u=z[:,0]-.01*z[:,1]
  roots=C.defaultdict(list)
  for r in pp:roots[r['family']].append(r)
  # root-level oracle compared to frozen prefix-only free. Label data are deterministic
  # conditional C0/B32 trajectories, not independent MC samples or optimal game values.
  oracle=[]
  for r in rs:
   rows=flatten([r]);x=[utility(v['z']) for v in rows]
   oracle.append(dict(family=r['family'],payoff_positive=any(v['z'][0]>0 for v in rows),utility_positive=max([0.]+x)>0,oracle=max([0.]+x),paid_oracle=max([0.]+[utility(v['z'])-.01*v['trace']['2']['extra'] for v in rows])))
  diag={}
  for k in (2,3):
   # Actual two-action observation noise; residualize against pre features and contrast utility.
   X=np.array([xvec(r,0,spec) for r in pp]);X=np.column_stack([X,u])
   Y=np.array([[r['trace'][str(k)]['y'][9],r['trace'][str(k)]['y'][18]] for r in pp])
   coef=np.linalg.solve(2*np.eye(X.shape[1])+X.T@(w[:,None]*X),X.T@(w[:,None]*Y))
   E=Y-X@coef;R=E.T@(w[:,None]*E)/sum(w)
   cov=float(R[0,1]);corr=cov/np.sqrt(R[0,0]*R[1,1]) if R[0,0]>0 and R[1,1]>0 else None
   diag[str(k)]=dict(residual_covariance=R.tolist(),residual_correlation=corr)
  out[sp]=dict(roots=len(rs),pairs=len(pp),families=len(roots),payoff_positive_pairs=int(sum(z[:,0]>0)),payoff_negative_pairs=int(sum(z[:,0]<0)),payoff_zero_pairs=int(sum(z[:,0]==0)),net_positive_pairs=int(sum(u>0)),oracle_positive_roots=sum(r['utility_positive'] for r in oracle),oracle_positive_payoff_roots=sum(r['payoff_positive'] for r in oracle),mean_oracle=sum(r['oracle'] for r in oracle)/len(oracle),mean_paid_oracle=sum(r['paid_oracle'] for r in oracle)/len(oracle),paired_residual=diag)
 (D/'DIAGNOSTIC86.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':main()
