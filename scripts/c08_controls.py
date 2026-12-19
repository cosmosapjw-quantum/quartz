import json,gzip,sys,copy
from pathlib import Path
from c08_guards import check
z=Path(sys.argv[1])
n=0
for model in ['171','174']:
 for scope in ['search','request']:
  a=iter(map(json.loads,gzip.open(next(z.glob('raw/d'+model+'a/trial.*/2026121514-'+scope+'.jsonl.gz')))))
  for k in range(4):
   r=next(a)
   assert r['i']<0
   args=(r['checkpoint'],r['observer'],scope,r['binary'])
   check(r,*args)
   for section,key,x in [('response','timeout',True),('response','wall_ms',float('nan')),('response','evaluator_sha256','x'),('response','observer_sha256','x'),('response','visit_probs',[]),('response','weights_digest',-1),('response','clock','virtual'),('','rtt_ns',0),('','failure','timeout'),('response','blocks',-1),('request','controller_mode','other')]:
    b=copy.deepcopy(r)
    (b[section] if section else b)[key]=x
    try:check(b,*args)
    except ValueError:n+=1
    else:raise RuntimeError(key)
print(n)
(z/'controls.json').write_text(json.dumps(dict(warmup=16,rejected=n,initial='Naive comparison of request and response rejected fixed. Protocol explicitly maps fixed to fixed_v5eb. Only this exact mapping is admitted.')))
