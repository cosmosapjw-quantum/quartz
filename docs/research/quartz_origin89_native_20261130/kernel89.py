"""Audit standalone Rust policy against frozen Python on actual retained snapshots."""
from paths89 import D,T,P87,P88,read,sha
import ctypes as c, collections as C,math,time,json
from early87 import action,should_go,gain
from collect88 import inputs,b
class Cell(c.Structure):
 _fields_=[('m',c.c_uint16),('safe',c.c_uint16),('n',c.c_uint32),('w',c.c_double),('p',c.c_double),('l',c.c_double),('u',c.c_double),('g',c.c_uint16*6)]
class Dec(c.Structure):
 _fields_=[('m',c.c_uint16),('go',c.c_uint16),('fallback',c.c_uint32),('gain',c.c_double),('margin',c.c_double)]
lib=c.CDLL(str(T/'libgeom89.so'));fn=lib.quartz_geom89;fn.argtypes=[c.POINTER(Cell),c.c_size_t,c.c_size_t,c.c_uint32,c.c_uint32,c.c_uint16];fn.restype=Dec
g=read(P87/'MODEL87.json')['grammars']['E13'];m=g['model'];sp=g['spec']
def args(s,seed):
 gd=dict(s['geometry']);bd={a:(l,u) for a,l,u in s['bounds']};safe=set(s['safe']);es=s['edges']
 cells=(Cell*len(es))(*[Cell(a,int(a in safe),n,w,p,*bd[a],(c.c_uint16*6)(*gd.get(a,[0]*6)[:6])) for a,n,w,p in es])
 return cells,len(es),len(s['history']),s['k'],seed,s['incumbent']
def check(s,seed,doc,ref):
 a=action(m,s,seed,sp,doc,ref,b);go=bool(should_go(m,s,seed,a,sp));x=fn(*args(s,seed));v=gain(m,s,seed,a) if s['k']!=4 else 0.
 if not x.fallback:assert (x.m,bool(x.go))==(a,go),(s['k'],seed,x.m,a,x.gain,v,x.margin)
 if s['k']!=4 and x.m==a:assert abs(x.gain-v)<1e-10
 return x,a,go,v
def main():
 from data87 import labels as old87
 from data88 import labels as old88
 doc,ref,_=inputs();ct=C.Counter();maxerr=0.;samples=[]
 for origin,p,labels in [(87,P87,old87),(88,P88,old88)]:
  for split in ('TRAIN','CAL','TEST'):
   for r in labels(split,p):
    for s in r['stages'].values():
     x,a,go,v=check(s,r['seed'],doc,ref);ct['snapshots']+=1;ct['native' if not x.fallback else 'fallback'+str(x.fallback)]+=1
     if s['k']!=4 and x.m==a:maxerr=max(maxerr,abs(x.gain-v))
     if s['k']!=4 and len(samples)<400:
      cells,n,h,k,seed,inc=args(s,r['seed'])
      samples.append([n,h,k,seed,inc,[[z.m,z.safe,z.n,z.w,z.p,z.l,z.u,*z.g] for z in cells]])
 # exact corpus used by separate allocator measurement; no synthetic new labels
 with (D/'ALLOC_INPUT89.txt').open('w') as f:
  for n,h,k,seed,inc,es in samples:f.write(' '.join(map(str,[n,h,k,seed,inc,*[v for row in es for v in row]]))+'\n')
 z=dict(counts=dict(ct),max_gain_abs_error=maxerr,alloc_samples=len(samples),lib=sha(T/'libgeom89.so'))
 (D/'KERNEL89.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('KERNEL',z,flush=True)
if __name__=='__main__':main()
