from paths97 import *
import options95 as op,numpy as np
GATES={'MEAN':0,'NET_LCB':1,'DIAG_LCB':2,'ENTROPIC':3}
FEATURES={'CORE':0,'FISH':1,'INTERACTION':2}
def projection(m,g):
 if m is None:return None
 v=np.array([1.,-.16]);w=np.asarray(m['M'])@v;S=np.asarray(m['S'])
 if g=='DIAG_LCB':S=np.diag(np.diag(S))
 sig=float(v@S@v);assert sig>=0.
 return dict(w=w.tolist(),p=[] if g=='MEAN' else m['P'],sigma=sig)
def main():
 models=read(D/'MODELS97.json');out=[];rng=np.random.default_rng(202611309705);n=0;err=0.
 for a,m in models.items():
  s=m['spec'];g=s['gate'];r=[projection(m['read'][str(k)],g) for k in (0,1)];v=projection(m['gain'],g)
  out.append(dict(name=a,features=FEATURES[s['features']],gate=GATES[g],short=True,retained=True,time_tax=m['time_tax'],read=r+[None,None],gain=[v,None,None]))
  for old,new in [(m['read']['0'],r[0]),(m['read']['1'],r[1]),(m['gain'],v)]:
   if new is None:continue
   for x in rng.uniform(-1,1,(200,len(new['w']))):
    z=float(x@np.asarray(new['w']))
    if g!='MEAN':
     q=max(0,float(x@np.asarray(new['p'])@x)*new['sigma']);z-=q if g=='ENTROPIC' else q**.5
    err=max(err,abs(z-op.predict(old,x,gate=g)));n+=1
 assert err<1e-12
 dump(D/'PROJECTED97.json',out);dump(D/'PROJECTION97.json',dict(cases=n,max_abs=err,source=sha(Path(__file__)),model=sha(D/'PROJECTED97.json')))
 print('PROJECTION97',n,err,flush=True)
if __name__=='__main__':main()
