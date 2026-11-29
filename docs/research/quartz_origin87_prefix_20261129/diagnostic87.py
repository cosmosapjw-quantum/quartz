from paths87 import D,read
from data87 import labels
from early87 import support,frozen_move,label,PRICE
from collect87 import inputs,b
from fractions import Fraction as F
import collections as C,json
# Adaptive-reference correction: theta=(1,0) or (0,1) equiprobably.
# Perfect early means have zero approximation/support error, but later reveal gains 1/2.
assert F(1,2)==max(F(1,2),F(1,2))
assert F(1)-F(1,2)==F(1,2)>F(4,100)
def main():
 doc,ref,_=inputs();out={}
 for sp in ('TRAIN','CAL','TEST'):
  rs=labels(sp,D);z={}
  for k in (0,1,2,4):
   rows=[]
   for r in rs:
    s=r['stages'][str(k)];f=frozen_move(r['stages']['4'],r['seed'],doc,ref,b,'KX5');u=lambda a:float(label(r,a)[0]-PRICE*label(r,a)[1]);refv=u(f)
    ids=support(s);best=max(u(a) for a in ids);saved=r['root_nn']-s['physical']
    rows.append(dict(positive=best-refv+PRICE*saved>1e-12,reference_in=f in ids,net=best-refv+PRICE*saved,loss=min(0,best-refv),samepay=any(label(r,a)[0]>=label(r,f)[0] for a in ids)))
   n=len(rows);z[str(k)]=dict(n=n,positive=sum(v['positive'] for v in rows),reference_in=sum(v['reference_in'] for v in rows),samepay=sum(v['samepay'] for v in rows),oracle_mean=sum(v['net'] for v in rows)/n)
  out[sp]=z
 (D/'DIAGNOSTIC87.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':main()
