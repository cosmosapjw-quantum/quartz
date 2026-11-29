"""Replay actual unmodified MathHarness GA against exact TRAIN input and result."""
from pathlib import Path
import json,random,hashlib
from mathharness_general.search import ga
D=Path(__file__).resolve().parent;rec=json.loads((D/'GA80.json').read_text());A=json.loads((D/'GA_INPUT80.json').read_text());assert len(A)==rec['population']==40
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(D/'GA_INPUT80.json')==rec['input_sha256'] and sha(ga.__file__)==rec['ga_sha256']
pop=[a[1] for a in A];scores={i:a[2] for i,a in enumerate(A)};ids={tuple(a[1]):a[0] for a in A};seen=set(ids);assert len(seen)==len(A)
GENES=['GAP','SUSC','JSD','GEOM','PREC','LATE','DUAL','CLIP','SHRINK','PRIOR','FISH','RESID','NOVEL','FOCUS','FRONT','RETAIN','VOTE'];rng=random.Random(rec['seed']);out=[]
for low in sorted(A,key=lambda a:(sum(a[2]),a[0]))[:6]:
 for attempt in range(1,2001):
  partner=ga._lexicase(pop,scores,rng);g=ga._mutate(ga._cross(low[1],partner,rng,7),rng,GENES,7)
  if tuple(g) not in seen and set(g)&(set(low[1])-{'DUAL'}):
   seen.add(tuple(g));out.append(dict(id=f'M80_{len(out)}',parents=[low[0],ids[tuple(partner)]],genes=g,attempts=attempt));break
 else:raise RuntimeError(low[0])
assert out==rec['children'];print('GA80 actual operator replay',out)
