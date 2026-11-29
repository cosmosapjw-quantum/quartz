from paths88 import D,T,P84,P83,ROOT,read,sha
from action83 import extract,pool,snapshot
from data83 import raw,unique
import gzip,json,collections
def rows(sp,loc=T):
 p=read(D/'PLAN88.json');l=read(loc/f'{sp}_LOCK.json')
 assert l['plan']==sha(D/'PLAN88.json') and l['runner']==sha(D/'collect88.py') and l['policy']==sha(D/'rescue88.py') and l['binary']==read(D/'BINARY88.json')['binary']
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
  z=extract(r,88,'HISTORY82');z['stages']=r['stages'];z['roles']=r['roles']
  from rescue88 import expanded
  for ss in z['stages'].values():assert set(map(str,expanded(ss,'EXPAND')))<={str(z['anchor']),*z['labels']}
  out.append(z)
 return out
def historical():
 with gzip.open(D/'HIST88.json.gz','rt') as f:return json.load(f)

def historical_stages():
 from paths88 import P87
 from data87 import labels as old
 r=[x for sp in ('TRAIN','CAL','TEST') for x in old(sp,P87)]
 assert len(r)==118
 return r
