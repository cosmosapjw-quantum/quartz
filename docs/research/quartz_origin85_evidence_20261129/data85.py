from paths85 import D,T,P84,P83,ROOT,read,sha
from action83 import extract,pool,snapshot
from data83 import raw,unique
import gzip,json,collections
def rows(sp,loc=T):
 p=read(D/'PLAN85.json');l=read(loc/f'{sp}_LOCK.json')
 assert l['plan']==sha(D/'PLAN85.json') and l['runner']==sha(D/'collect85.py') and l['policy']==sha(D/'sensors85.py') and l['binary']==read(D/'BINARY85.json')['binary']
 seen=set();rs=[]
 for f in l['files']:
  assert sha(loc/f['file'])==f['sha256']
  for x in raw(loc/f['file']):
   j=x['job'];s=x['seed'];key=(j['id'],s);assert key not in seen;seen.add(key)
   assert j in p['jobs'] and j['split']==sp and s in p['seeds']
   for r in x['roots']:
    assert r['job']==j and r['seed']==s and set(r['arms'])==set(p['arms']);rs.append(r)
 assert seen=={(j['id'],s) for j in p['jobs'] if j['split']==sp for s in p['seeds']}
 assert len(rs)==l['counts']['eligible']
 return rs
def labels(sp,loc=T):
 out=[]
 for r in rows(sp,loc):
  z=extract(r,85,'HISTORY82');z['targets']={a:dict(obs=v['obs'],extra=v['extra'],trace=v['trace']) for a,v in r['targets'].items()}
  assert set(map(int,z['targets']))==set(pool(z['pre'],z['anchor']))-{z['anchor']}
  assert set(z['targets'])<=set(z['labels'])
  out.append(z)
 return out
def historical():
 with gzip.open(D/'HIST85.json.gz','rt') as f:return json.load(f)

def historical_targets():
 from data84 import rows as oldrows
 from sensors85 import trace
 out=[]
 for sp in ('TRAIN','CAL','TEST'):
  for r in oldrows(sp,P84):
   z=extract(r,84,'HISTORY82')
   z['targets']={a:dict(trace=trace(z['pre'],v['result'],int(a)),extra=v['extra']) for a,v in r['targets'].items()}
   for a,v in z['targets'].items():assert abs(v['trace']['4']['y'][0]-r['targets'][a]['obs'])<1e-12 and v['trace']['4']['extra']==v['extra']
   out.append(z)
 assert len(out)==76 and sum(len(r['targets']) for r in out)==283
 return out
