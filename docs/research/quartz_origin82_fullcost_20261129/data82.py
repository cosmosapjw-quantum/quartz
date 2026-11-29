from paths82 import D,T,read,sha
from history82 import reduced
import gzip,json
def raw(f):
 with gzip.open(f,'rt') as s:yield from map(json.loads,s)
def rows(sp,loc=T):
 p=read(D/'PLAN82.json');l=read(loc/f'{sp}_LOCK.json')
 assert l['plan']==sha(D/'PLAN82.json') and l['runner']==sha(D/'collect82.py') and l['policy']==sha(D/'policy82.py') and l['binary']==p['binary_sha256']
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
  z=reduced(r,82);z['base_nn']=r['arms']['C0']['result']['actual_nn'];out.append(z)
 return out
def historical():
 with gzip.open(D/'HIST82.json.gz','rt') as f:return json.load(f)
