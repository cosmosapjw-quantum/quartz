from paths98 import *
from project97 import projection,FEATURES,GATES
import options95 as op,numpy as np
def main():
 out=[];n=0;err=0.;rng=np.random.default_rng(202611309804)
 for a,m in read(D/'MODELS98.json').items():
  sp=m['spec'];g=sp['gate'];z=projection(m['read'],g)
  out.append(dict(name=a,features=FEATURES[sp['features']],gate=GATES[g],short=True,retained=True,challenge98=True,time_tax=0.,read=[z,None,None,None],gain=[None,None,None]))
  if z is None:continue
  for x in rng.uniform(-1,1,(300,len(z['w']))):
   v=float(x@np.asarray(z['w']))
   if g!='MEAN':
    q=max(0.,float(x@np.asarray(z['p'])@x)*z['sigma']);v-=q if g=='ENTROPIC' else q**.5
   err=max(err,abs(v-op.predict(m['read'],x,gate=g)));n+=1
 assert err<1e-12
 dump(D/'PROJECTED98.json',out);dump(D/'PROJECTION98.json',dict(n=n,error=err,sha256=sha(D/'PROJECTED98.json')))
 print('PROJECTION98',n,err)
if __name__=='__main__':main()
