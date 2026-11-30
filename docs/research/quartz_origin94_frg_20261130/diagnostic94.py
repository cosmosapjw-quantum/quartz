"""Supplied-law compression diagnostics on development data only."""
from paths94 import *
from fit94 import load_rows
from theory94_kernel import contrast_projection
import numpy as np,json,collections as C

def main():
 rows,counts=load_rows();out={};v=np.array([1.,-.01])
 for kind in ('all_development','actual_only'):
  rr=[r for r in rows if kind=='all_development' or not r['prior']]
  ct=C.Counter((r['family'],'PRIOR' if r['prior'] else r['source']) for r in rr)
  w=np.array([(.5 if r['prior'] else 1.)/ct[r['family'],'PRIOR' if r['prior'] else r['source']] for r in rr]);w/=w.sum()
  X=np.array([r['x'] for r in rr],dtype=float);Y=np.array([r['z'] for r in rr],dtype=float);constant_x=np.ptp(X,axis=0)==0;constant_y=np.ptp(Y,axis=0)==0
  xm=w@X;ym=w@Y;X-=xm;Y-=ym;X[:,constant_x]=0.;Y[:,constant_y]=0.
  S=X.T@(w[:,None]*X);D0=Y.T@(w[:,None]*Y);C0=Y.T@(w[:,None]*X)
  scales=np.sqrt(np.maximum(np.diag(S),0));nz=scales>0
  inv=np.zeros_like(scales);inv[nz]=1/scales[nz]
  R=S*inv[:,None]*inv[None,:]
  # Target direction uses the same standardized support as the diagnostic.
  ev,U=np.linalg.eigh((R+R.T)/2);keep=ev>1e-12*max(0.,float(ev.max(initial=0.)))
  pinv=(U[:,keep]/ev[keep])@U[:,keep].T
  Tcontrast=(v@C0*inv)@pinv*inv
  maps={'FULL':np.eye(20),'CORE':np.eye(20)[list(range(13))+[18,19]],'FISH':np.eye(20)[list(range(16))+[18,19]],'CONTRAST1':Tcontrast[None,:]}
  projections={n:contrast_projection(D0,S,C0,T0,v) for n,T0 in maps.items()}
  out[kind]=dict(rows=len(rr),families=len({r['family'] for r in rr}),cov_targets=D0.tolist(),observation_covariance=S.tolist(),cross_covariance=C0.tolist(),contrast_map=Tcontrast.tolist(),diagnostics=projections,scope='weighted fitted Gaussian moment law for currently observed features and paired labels; prospective-probe value and population calibration unresolved')
 z=dict(input_counts=counts,groups=out,source=sha(D/'diagnostic94.py'),kernel=sha(D/'theory94_kernel.py'),dataset_locks=counts['locks'],unknown_uniform_error=None)
 (D/'DIAGNOSTIC94.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print('DIAGNOSTIC94',json.dumps({k:{n:d['lost_net_innovation'] for n,d in g['diagnostics'].items()} for k,g in out.items()}),flush=True)
if __name__=='__main__':main()
