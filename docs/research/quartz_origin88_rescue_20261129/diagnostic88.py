"""Scoped, post-fit decision diagnostic; no retuning."""
from paths88 import D,read
from data88 import labels
from collect88 import inputs,b
from fit88 import one,frozen,fm,metrics
from early87 import label,utility,PRICE,frozen_move
from rescue88 import expanded,early,decision
import collections as C,json
def main():
 doc,ref,_=inputs();m=read(D/'MODEL88.json');rs=labels('TEST',D)
 out={}
 for a in ('KX5','VX2','GEOM','ENTROPY','BAYES0','BAYES1','BAYES2','BAYES4'):
  out[a]=[frozen(r,a,doc,ref) for r in rs]
 for a,g in m['grammars'].items():out[a]=[one(g['model'],r,g['spec'],doc,ref) for r in rs]
 for a,g in m['aliases'].items():out[a]=out[g]
 k0=out['KX5'];geom=out['GEOM'];summary={}
 for a,vs in out.items():
  ds=[x['net']-y['net'] for x,y in zip(vs,k0)];dp=[x['d']-y['d'] for x,y in zip(vs,k0)]
  summary[a]=dict(root=metrics(rs,vs),family=fm(rs,vs),vs_kx5=dict(net=sum(ds)/len(ds),payoff=sum(dp)/len(dp),payoff_harm=sum(x<0 for x in dp),payoff_help=sum(x>0 for x in dp)),vs_geom=dict(net=sum(x['net']-y['net'] for x,y in zip(vs,geom))/len(rs),changed=sum(x['chosen']!=y['chosen'] for x,y in zip(vs,geom)),stops=dict(C.Counter(str(x['k']) for x in vs))))
 # A root-level comparison of actual scope coverage, not an inferred optimal-play oracle.
 oracle={}
 for sp in ('TRAIN','CAL','TEST'):
  rr=labels(sp,D);z={}
  for k in (0,1,2,4):
   for support in ('FROZEN','FIXED','EXPAND'):
    c=C.Counter();net=0.
    for r in rr:
     s=r['stages'][str(k)];f=frozen_move(r['stages']['4'],r['seed'],doc,ref,b,'KX5');ids=expanded(s,support);q=utility(label(r,f));u=max(utility(label(r,a)) for a in ids)-q+PRICE*(r['root_nn']-s['physical'])
     c['n']+=1;c['reference_in']+=int(f in ids);c['samepay']+=int(any(label(r,a)[0]>=label(r,f)[0] for a in ids));c['positive']+=int(u>1e-12);net+=u
    z[f'{k}/{support}']=dict(c,mean=net/len(rr))
  oracle[sp]=z
 # List only research case identifiers and recorded label contrasts; no posthoc fit.
 fail=[]
 for r,g,k in zip(rs,geom,k0):
  if g['d']<k['d']:
   s=r['stages']['0'];fail.append(dict(family=r['family'],seed=r['seed'],history=r['history'],roles=r['roles'],geom=g['chosen'],kx5=k['chosen'],payoff=g['d']-k['d'],cost=g['f']+g['root']-k['f']-k['root'],support={t:k['chosen'] in expanded(s,t) for t in ('FROZEN','FIXED','EXPAND')}))
 z=dict(summary=summary,oracle=oracle,geom_harm=fail,scope='fixed C0/B32 continuation, U8 sensitivity, measured candidate support only; no posthoc fit')
 (D/'DIAGNOSTIC88.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
 print('TEST summary',json.dumps({k:v for k,v in summary.items() if k in ('KX5','VX2','GEOM','ENTROPY','CHOSEN','NORESCUE','CAT','GAUSS','DOWN','JOINT','ADD','SEQ','SEQ_G','FIXED','EXPAND','EXPAND_SEQ','EVOLVED88')}),flush=True)
 print('ORACLE',json.dumps(oracle['TEST']),flush=True);print('GEOM_HARM',json.dumps(fail),flush=True)
if __name__=='__main__':main()
