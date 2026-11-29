from plan81 import D,T,read,sha
import gzip,json
def raw(f):
 with gzip.open(f,'rt') as stream:yield from map(json.loads,stream)
def rows(sp,loc=T):
 p=read(D/'PLAN81.json');l=read(loc/f'{sp}_LOCK.json')
 assert l['plan']==sha(D/'PLAN81.json') and l['runner']==sha(D/'collect81.py') and l['policy']==sha(D/'policy81.py') and l['binary']==p['binary_sha256']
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
