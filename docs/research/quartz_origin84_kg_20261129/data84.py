from paths84 import D,T,P83,ROOT,read,sha
from action83 import extract,pool,snapshot
from data83 import raw,unique
import gzip,json,collections
def rows(sp,loc=T):
 p=read(D/'PLAN84.json');l=read(loc/f'{sp}_LOCK.json')
 assert l['plan']==sha(D/'PLAN84.json') and l['runner']==sha(D/'collect84.py') and l['policy']==sha(D/'kg84.py') and l['binary']==read(D/'BINARY84.json')['binary']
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
  z=extract(r,84,'HISTORY82');z['targets']={a:dict(obs=v['obs'],extra=v['extra'],post=snapshot(z['pre'],v['result'])) for a,v in r['targets'].items()}
  assert set(map(int,z['targets']))==set(pool(z['pre'],z['anchor']))-{z['anchor']}
  assert set(z['targets'])<=set(z['labels'])
  out.append(z)
 return out
def historical():
 with gzip.open(D/'HIST84.json.gz','rt') as f:return json.load(f)
