"""Replay actual sandbox operator sequence from immutable measured case archive."""
import hashlib,json,random
from pathlib import Path
from mathharness_general.search import ga
D=Path(__file__).resolve().parent
j=json.loads((D/'GA77.json').read_text()); a=json.loads((D/'ARCHIVE77.json').read_text())['archive']; byid={r['id']:r for r in a}
A=[(i,byid[i]['genes'],[round(x,9) for x in byid[i]['fitness']['cases']]) for i in j['parent_pool']]
assert hashlib.sha256(Path(ga.__file__).read_bytes()).hexdigest()==j['ga_sha256']
GENES=['GAP','SUSC','JSD','GEOM','PREC','LATE','DUAL','CLIP','SHRINK','PRIOR','FISH','RESID','NOVEL','FOCUS','FRONT','RETAIN','VOTE']
rng=random.Random(j['seed']);pop=[r[1] for r in A];scores={i:r[2] for i,r in enumerate(A)};ids={tuple(r[1]):r[0] for r in A};seen=set(ids);children=[]
for low in A[:2]:
 for _ in range(1000):
  partner=ga._lexicase(pop,scores,rng);g=ga._cross(low[1],partner,rng,7);g=ga._mutate(g,rng,GENES,7)
  if tuple(g) not in seen and set(g)&(set(low[1])-{'DUAL'}) and 'DUAL' in g:
   seen.add(tuple(g));children.append({'id':'REVIVE_'+low[0],'genes':g,'parents':[low[0],ids[tuple(partner)]],'op':'cross+mutate'});break
 else:raise RuntimeError('no revival')
assert children==j['children'];print('GA replay matches',children)
