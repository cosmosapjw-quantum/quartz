"""Native all-candidate and pair geometry, matched-dimension capacity control."""
from plan69 import D,T,P,sha,read
import ctypes as C,sys,math
sys.path.insert(0,str(P));import evidence68 as ref
FULL=ref.FULL
_lib=None
def library():
    global _lib
    if _lib is None:
        p=T/'libquartz_geometry7.so';lock=read(D/'BINARY_LOCK.json');assert sha(p)==lock['geometry_sha256']
        _lib=C.CDLL(str(p))
        for name in ('quartz_geometry7_v1','quartz_geometry7_full_v1'):
            f=getattr(_lib,name);f.argtypes=[C.c_uint64,C.c_uint64,C.c_int32,C.c_uint64,C.POINTER(C.c_uint16),C.c_size_t];f.restype=C.c_int32
    return _lib
def counts(h,ms,full=False):
    a,b,p=ref.board(h);mask=sum(1<<m for m in ms);assert len(set(ms))==len(ms) and ms and all(0<=m<49 for m in ms)
    out=(C.c_uint16*392)();f=library().quartz_geometry7_full_v1 if full else library().quartz_geometry7_v1
    assert f(a,b,p,mask,out,392)==0
    return {str(m):list(out[8*m:8*m+8]) for m in ms}
def ref_counts(h,ms):
    ans={}
    for m in ms:
        g,_=ref.candidate(h,m)
        ans[str(m)]=[len(g[s][k]) for s in ('own','opp') for k in ('wins','pairs','forks')]+[g['reply_count'],g['legal_count']]
    return ans
def vec(row):return [v/(1+v) for v in row[:6]]+[row[6]/max(1,row[7])]
def cap(x):
    assert len(x)==9
    return x+[x[i]*x[j] for i in range(1,7) for j in range(i,7)]
def features(r,z=None):
    a,b,x=ref.old_features(r);out={'OLD':x,'CAP':cap(x)}
    if z is not None:
        u,v=vec(z[str(a)]),vec(z[str(b)]);out['GEOM']=x+u+v+[(y-w)/2 for w,y in zip(u,v)]
    return out
def observe(r,all_safe=False):
    a,b,x=ref.old_features(r);assert a!=b
    ms=r['allocation65']['safe'] if all_safe else [a,b];z=counts(r['history'],ms)
    return dict(a=a,b=b,counts=z,features=features(r,z))
def apply(r,kind,model):
    if 'allocation65' not in r:return r['move'],None
    a,b,x=ref.old_features(r)
    if a==b:return a,dict(a=a,b=b,chosen=a,kind=kind,observation=None,r=None,q=None,gain=None)
    if kind in ('GEOM','G68'):z=observe(r);v=z['features']['GEOM']
    else:z=dict(a=a,b=b,counts=None,features=features(r));v=z['features'][kind]
    rr,qq,g=ref.predict(model,v);m=ref.choose(a,b,rr,qq)
    return m,dict(a=a,b=b,chosen=m,kind=kind,observation=z,r=rr,q=qq,gain=g)
