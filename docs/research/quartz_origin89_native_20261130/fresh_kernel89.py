from paths89 import D,read,sha,T
from data89 import labels
from kernel89 import check,fn,args,m,sp
from collect89 import inputs,b
from early87 import action,should_go
import json,collections as C
def main():
 doc,ref,_=inputs();out={}
 for split in ('TRAIN','CAL','TEST'):
  c=C.Counter();err=0.
  for r in labels(split,D):
   for ss in r['stages'].values():
    d,a,go,v=check(ss,r['seed'],doc,ref);c['snapshots']+=1;c['native' if not d.fallback else 'fallback'+str(d.fallback)]+=1
    if ss['k']!=4 and d.m==a:err=max(err,abs(d.gain-v))
  out[split]=dict(counts=dict(c),maxerr=err)
 (D/'FRESH_KERNEL89.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('fresh kernel parity',out)
if __name__=='__main__':main()
