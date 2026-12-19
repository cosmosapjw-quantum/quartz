"""Fit a multiplicative correction to persistence residuals using only training groups."""
import json,numpy as np,sys
d=np.load(sys.argv[1])
y=d['block_us'][d['partition']=='train']
x=y[:,0,None]
res=y[:,1:]-x
beta=(x*res).sum()/(7*(x*x).sum())
print(json.dumps(dict(scale=1+beta,parent_rmse=float(np.sqrt(np.mean(res**2))),child_rmse=float(np.sqrt(np.mean((res-beta*x)**2))),rows=len(y),train_residuals=res.tolist())))
