"""Post-fit exploratory signal-resolution diagnostic, no model or policy changes."""
from plan72 import D,T,read,sha
from collections import Counter
import gzip,json,numpy as np,math
def main():
 with gzip.open(T/'DATA.json.gz','rt') as f:rows=json.load(f)
 out={}
 for sp in ('TRAIN','CAL','LOCALTEST'):
  rr=[r for r in rows if r['split']==sp];N=Counter(r['domain'] for r in rr)
  for op in (5,6):
   wt=np.array([1/(len(N)*N[r['domain']]) for r in rr]);v=np.array([r['obs'][str(op)]['v'] for r in rr]);q=np.array([r['obs'][str(op)]['pred'] for r in rr]);e=(v-q)/2
   labels=np.array([r['d'][op-5]/4 for r in rr]);other=np.array([r['d'][6-op]/4 for r in rr])
   br=Counter(tuple(r['obs'][str(op)]['raw']) for r in rr);be=Counter(tuple(r['obs'][str(op)]['res']) for r in rr)
   assert np.all(np.abs(e)<=1+1e-12)
   def corr(a,b):
    aa=a-wt@a;bb=b-wt@b;den=math.sqrt(float(wt@(aa*aa))*float(wt@(bb*bb)));return float(wt@(aa*bb)/den) if den else None
   def sig(a):
    return dict(mean=float(wt@a),sd=math.sqrt(float(wt@((a-wt@a)**2))),min=float(a.min()),max=float(a.max()),quantiles=np.quantile(a,[0,.05,.25,.5,.75,.95,1]).tolist(),abs_max=float(abs(a).max()),nonzero=int(np.sum(a!=0)),corr_queried=corr(a,labels),corr_other=corr(a,other))
   c=dict(roots=len(rr),raw_bins={str(k):v for k,v in br.items()},res_bins={str(k):v for k,v in be.items()},signal={k:sig(a) for k,a in [('raw_rival',v[:,0]),('raw_anchor',v[:,1]),('res_rival',e[:,0]),('res_anchor',e[:,1]),('raw_diff',(v[:,0]-v[:,1])/2),('res_diff',(e[:,0]-e[:,1])/2),('res_common',(e[:,0]+e[:,1])/2)]},actual_joint_correlation=corr(labels,other))
   out[sp+':'+str(op)]=c
 z=dict(scope='exploratory after frozen fit, no retuning; raw Pearson weighted correlations not independent significance estimates',model_sha256=sha(D/'MODEL.json'),data_sha256=sha(T/'DATA.json.gz'),groups=out)
 (T/'RESIDUAL_DIAGNOSTIC.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 for k,v in out.items():
  print(k,'raw',v['raw_bins'],'res',v['res_bins'],'jointcorr',v['actual_joint_correlation'],flush=True)
  for n,s in v['signal'].items():print(n,{x:s[x] for x in ('sd','abs_max','nonzero','corr_queried','corr_other')},flush=True)
if __name__=='__main__':main()
