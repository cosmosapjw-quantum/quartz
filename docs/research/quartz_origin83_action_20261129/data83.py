from paths83 import D,T,ROOT,read,sha
from action83 import extract,pool
import gzip,json,collections
def raw(f):
 with gzip.open(f,'rt') as s:yield from map(json.loads,s)
def rows(sp,loc=T):
 p=read(D/'PLAN83.json');l=read(loc/f'{sp}_LOCK.json')
 assert l['plan']==sha(D/'PLAN83.json') and l['runner']==sha(D/'collect83.py') and l['policy']==sha(D/'action83.py') and l['binary']==p['binary_sha256']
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
 rs=[extract(r,83,'HISTORY82') for r in rows(sp,loc)]
 for r in rs:
  for s in ('pre','post'):assert set(pool(r[s],r['anchor']))<={r['anchor'],*map(int,r['labels'])}
 return rs
def historical():
 with gzip.open(D/'HIST83.json.gz','rt') as f:return json.load(f)
def unique(rs):
 seen={};out=[];dup=0
 for r in rs:
  keep={}
  for a,z in r['labels'].items():
   k=(r['regime'],r['seed'],tuple(map(tuple,r['board'])),r['anchor'],a)
   if k in seen:assert seen[k]==z['z'];dup+=1;continue
   seen[k]=z['z'];keep[a]=z
  if keep:out.append(dict(r,labels=keep))
 return out,len(seen),dup
