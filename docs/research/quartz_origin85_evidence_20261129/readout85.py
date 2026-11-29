from paths85 import T
from action83 import pool,feature
from policy83 import vector,score
import ctypes as c,numpy as np
_lib=None
def native(model,pre,base,seed,stage,spec,price=.01):
 global _lib
 if _lib is None:
  _lib=c.CDLL(str(T/'libreadout84.so'))
  f=_lib.quartz_readout84
  f.argtypes=[c.c_size_t,c.c_size_t,c.c_uint16,c.POINTER(c.c_uint16),c.POINTER(c.c_double),c.POINTER(c.c_double),c.POINTER(c.c_double),c.c_double,c.c_uint8,c.POINTER(c.c_double)]
  f.restype=c.c_int32
 assert spec['gate'] in ('MEAN','LCB')
 ids=pool(pre,base['anchor'],spec['pool']);d=len(model['M']);a=np.array(ids,dtype=np.uint16)
 x=np.array([vector(feature(pre,base,i,seed,stage),spec['groups']) if i!=base['anchor'] else [0.]*d for i in ids],dtype=np.float64)
 v=np.array([1.,-price])*model['scale'];w=np.ascontiguousarray(np.asarray(model['M'])@v);P=np.ascontiguousarray(model['P'],dtype=np.float64)
 sig=float(v@np.asarray(model['Sigma'])@v);out=np.zeros(len(a))
 p=lambda x:x.ctypes.data_as(c.POINTER(c.c_double))
 choice=_lib.quartz_readout84(len(a),d,base['anchor'],a.ctypes.data_as(c.POINTER(c.c_uint16)),p(x),p(w),p(P),sig,int(spec['gate']=='LCB'),p(out))
 assert choice in ids
 return choice,dict(zip(map(str,ids),out.tolist()))
