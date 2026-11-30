from paths96 import *
import numpy as np
import options95 as op
IDS=['M3','O02','MUT0','MUT1']
GATES={'MEAN':0,'NET_LCB':1,'DIAG_LCB':2,'ENTROPIC':3}
FEATURES={'CORE':0,'FISH':1,'INTERACTION':2}
def projection(m,gate):
 if m is None:return None
 v=np.array([1.,-.16]);beta=np.asarray(m['M'])@v
 S=np.asarray(m['S'])
 if gate=='DIAG_LCB':S=np.diag(np.diag(S))
 sig=float(v@S@v);assert sig>=0
 return dict(w=beta.tolist(),p=[] if gate=='MEAN' else m['P'],sigma=sig)
def main():
 mods=read(D/'MODELS96.json');z=[]
 for a in IDS:
  m=mods[a];s=m['spec'];g=s['gate']
  z.append(dict(name=a,features=FEATURES[s['features']],gate=GATES[g],short=s['horizon']=='SHORT',read=[projection(m['read'][str(k)],g) for k in (0,1,2,4)],gain=[projection(m['gain'][str(k)],g) for k in (1,2,4)]))
 dump(D/'PROJECTED96.json',z)
 # Verify projection numerically against actual old predictor over bounded sample feature vectors.
 rng=np.random.default_rng(202611309604);err=0;n=0
 for a,p in zip(IDS,z):
  m=mods[a];g=m['spec']['gate']
  for key,ks in [('read',(0,1,2,4)),('gain',(1,2,4))]:
   for k,w in zip(ks,p[key]):
    if w is None:continue
    for x in rng.uniform(-1,1,(200,len(w['w']))):
     u=float(x@np.asarray(w['w']))
     if g!='MEAN':
      var=max(0,float(x@np.asarray(w['p'])@x)*w['sigma']);u-=np.sqrt(var) if g in ('NET_LCB','DIAG_LCB') else var
     t=op.predict(m[key][str(k)],x,gate=g);err=max(err,abs(u-t));n+=1
 assert err<1e-12
 dump(D/'PROJECTION_CHECK96.json',dict(cases=n,max_abs=err,model_sha256=sha(D/'PROJECTED96.json')))
 print('PROJECTION',n,err,flush=True)
if __name__=='__main__':main()
