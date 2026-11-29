from plan76 import D,P,T,read,raw,sha
from budget76 import FEATURES,feat
import json,collections
def main():
 doc=read(P/'MODEL.json')['O73'];pl=read(D/'PLAN.json');assert sha(P/'MODEL.json')==pl['parent_model_sha256']
 features={k:[] for k in FEATURES};seen=set();source=[]
 for mode in ('MAIN','ARCHIVE','NOVEL','TRANSFER'):
  lock=read(P/(mode+'_LOCK.json'));source.append(dict(panel=mode,sha256=sha(P/(mode+'_LOCK.json'))))
  for m in lock['files']:
   f=P/m['file'];assert sha(f)==m['sha256']
   for z in raw(f):
    g=z['C0']
    for r in g['rows']:
     if 'resident75' not in r:continue
     k=(g['seed'],tuple(r['history']),g['color'])
     if k in seen:continue
     seen.add(k);p=r['resident75']['prefix'];v=feat(p,r['gvoc75']['decision'])
     for a,b in v.items():features[a].append(b)
 for v in features.values():v.sort()
 o=dict(features=features,n=len(seen),sources=source,scope='historical O75 C0, pre-outcome difficulty features only',old_model_sha256=pl['parent_model_sha256'])
 (D/'REFERENCE.json').write_text(json.dumps(o,sort_keys=True,indent=2)+'\n')
 print('historical unique unresolved roots',len(seen))
if __name__=='__main__':main()
