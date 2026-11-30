from paths91 import *
from ga_ops89 import _lexicase,_cross,_mutate
import gzip,json,collections as C,math,random
def fammean(z):
 d=C.defaultdict(list)
 for f,v in z:d[f].append(v)
 return (sum(sum(x)/len(x) for x in d.values())/len(d),len(d)) if d else (0.,0)
def main():
 g=read(P90/'GA90.json');rr=[];locks={}
 for sp in ('TRAIN','CAL','TEST'):
  l=read(P90/f'{sp}_LOCK.json');locks[sp]=sha(P90/f'{sp}_LOCK.json')
  for f in l['files']:
   p=P90/f['file'];assert sha(p)==f['sha256']
   for e in map(json.loads,gzip.open(p,'rt')):
    for r in e['roots']:rr.append((e,r))
 assert len(rr)==170
 kids={x['id']:x['genes'] for x in g['children']}
 def val(r,a):
  z=r['contrasts']['GEOM'][a];return z['d']-.01*z['n']
 weights={}
 for token,o in g['weights'].items():
  ys=[a for a,genes in kids.items() if token in genes];ns=[a for a,genes in kids.items() if token not in genes]
  mu,n=fammean((r['family'],sum(val(r,a) for a in ys)/len(ys)-sum(val(r,a) for a in ns)/len(ns)) for e,r in rr) if ys and ns else (0.,0)
  prior=o['shrunk'];q=(330*prior+n*(mu*n/(n+8)))/(330+n)
  weights[token]=dict(prior=prior,occupancy_credit=mu,occupancy_families=n,shrunk=q,multiplicity=max(1,min(32,round(8*math.exp(max(-2,min(2,q/.05)))))))
 bank=[t for t,o in weights.items() for _ in range(o['multiplicity'])]
 pop=[a[1] for a in g['inputs']];scores={i:a[2] for i,a in enumerate(g['inputs'])};ident={tuple(a[1]):a[0] for a in g['inputs']}
 weak=sorted(kids,key=lambda a:(fammean((r['family'],val(r,a)) for e,r in rr)[0],a))[:3]
 used=set(ident)|set(map(tuple,kids.values()));rng=random.Random(2026113091);children=[]
 for a in weak:
  for i in range(1,3001):
   partner=_lexicase(pop,scores,rng);v=_mutate(_cross(kids[a],partner,rng,7),rng,bank,7)
   if tuple(v) not in used and set(v)&(set(kids[a])-{'DUAL'}):
    used.add(tuple(v));children.append(dict(id=f'M91_{len(children)}',parents=[a,ident[tuple(partner)]],genes=v,attempt=i));break
  else:raise RuntimeError(a)
 out=dict(historical_roots=g['roots'],historical_families=g['families'],historical_labels=g['native_labels'],occupancy_roots=len(rr),occupancy_program_labels=len(rr)*len(kids),weights=weights,children=children,locks=locks,old=sha(P90/'GA90.json'),operators=sha(P89/'ga_ops89.py'),scope='old proposal prior plus separately estimated within-six-parent occupancy credit; not pooled causal effects')
 (D/'GA91.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('GA91',len(rr),children,{k:v['multiplicity'] for k,v in weights.items()})
if __name__=='__main__':main()
