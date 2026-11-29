"""Read locked actual raw shards and merge only additive child evidence."""
from plan80 import D,T,read,sha
import json,gzip
def raw(f):
 with gzip.open(f,'rt') as stream:yield from map(json.loads,stream)
def readlock(split,loc=T):
 p=read(D/'PLAN80.json');l=read(loc/f'{split}_LOCK.json')
 assert l['plan']==sha(D/'PLAN80.json') and l['runner']==sha(D/'collect80.py') and l['policy']==sha(D/'policy80.py')
 if split=='CHILD':assert l['train_lock']==sha(loc/'TRAIN_LOCK.json') and l['ga']==sha(D/'GA80.json')
 else:
  assert l['binary']==p['binary_sha256']
  if split in ('CAL','TEST'):assert l['ga']==sha(D/'GA80.json')
 for f in l['files']:assert sha(loc/f['file'])==f['sha256']
 return l
def rows(split,loc=T,children=True):
 p=read(D/'PLAN80.json');l=readlock(split,loc);seen=set();roots=[]
 for f in l['files']:
  for x in raw(loc/f['file']):
   j=x['job'];s=x['seed'];key=(j['id'],s);assert key not in seen;seen.add(key)
   assert j in p['jobs'] and j['split']==split and s in p['seeds']
   for r in x['roots']:
    assert r['job']==j and r['seed']==s
    roots.append(r)
 assert seen=={(j['id'],s) for j in p['jobs'] if j['split']==split for s in p['seeds']}
 assert len(roots)==l['counts']['eligible']
 if split=='TRAIN' and children:
  ll=readlock('CHILD',loc);by={(r['job']['id'],r['seed'],tuple(r['history'])):r for r in roots};assert len(by)==len(roots)
  keys=set()
  for f in ll['files']:
   for x in raw(loc/f['file']):
    key=(x['job_id'],x['seed'],tuple(x['history']));assert key not in keys and key in by;keys.add(key);r=by[key]
    assert not(set(x['arms'])&set(r['arms'])) and not(set(x['new_continuations'])&set(r['continuations']))
    r['arms'].update(x['arms']);r['continuations'].update(x['new_continuations']);r['program_nn']+=x['program_nn'];r['continuation_nn']+=x['continuation_nn']
  assert keys==set(by) and len(keys)==ll['counts']['roots']
 return roots
