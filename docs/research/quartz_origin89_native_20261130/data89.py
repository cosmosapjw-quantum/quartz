from paths89 import D,T,P84,P83,ROOT,read,sha
from action83 import extract,pool,snapshot
from data83 import raw,unique
import gzip,json,collections
def rows(sp,loc=T):
 p=read(D/'PLAN89.json');l=read(loc/f'{sp}_LOCK.json')
 assert l['plan']==sha(D/'PLAN89.json') and l['runner']==sha(D/'collect89.py') and l['policy']==sha(D/'bridge89.py') and l['binary']==read(D/'BINARY89.json')['binary']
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
  z=extract(r,89,'HISTORY82');z['stages']=r['stages'];z['roles']=r['roles']
  from rescue88 import expanded
  for ss in z['stages'].values():assert set(map(str,expanded(ss,'EXPAND')))<={str(z['anchor']),*z['labels']}
  out.append(z)
 return out
def historical():
 with gzip.open(D/'HIST89.json.gz','rt') as f:return json.load(f)


def historical_stages():
 from paths89 import P87,P88
 from data87 import labels as l87
 from data88 import labels as l88
 r=[x for p,fn in ((P87,l87),(P88,l88)) for sp in ('TRAIN','CAL','TEST') for x in fn(sp,p)]
 assert len(r)==287
 return r
