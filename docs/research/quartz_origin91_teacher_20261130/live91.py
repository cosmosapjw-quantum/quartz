from paths91 import *
from common91 import setup,search,load_eval,old_callback,b
from bridge91 import TeacherResident
import gzip,json,collections as C
def norm(s):return {k:v for k,v in s.items() if k!='rescued91'}
def compare(a,t,c,seed,ctx):
 for k in ('history','played','kind','cap','actual_nn','cache_receipt','votes','proof','nn','visits','terminal_leaves'):
  assert a.get(k)==t.get(k)==c.get(k),(k,a['history'])
 if 'prefix87' not in a:assert 'teacher91' not in t and 'teacher91' not in c;return 0,0,0.
 ss=a['prefix87']['trace'];dd=t['geom89']['decisions'];ts=t['teacher91']['trace']
 assert ss==[norm(x) for x in t['prefix87']['trace']]
 assert t['geom89']==c['geom89'] and t['teacher91']==c['teacher91']
 assert c['prefix87']['paths']==ss[-1]['paths']
 assert c['prefix87']['trace']==[s for s,d in zip(t['prefix87']['trace'],dd) if not d['native']]
 rr=a['rescue90'];assert rr['rescued']==t['teacher91']['rescued'];assert len(rr['decisions'])==len(dd)==len(ts)
 err=0.
 for x,y,z in zip(rr['decisions'],dd,ts):
  assert all(x[k]==y[k] for k in ('k','go','move')) and z['after']==(z['before'] or x['trigger'])
  if z['gain'] is not None:
   assert x['posterior'] is not None
   err=max(err,abs(z['gain']-x['posterior']['gain']))
   assert err<1e-12
 return len(dd),sum(not x['native'] for x in dd),err
def main():
 ctx=setup();counts=C.Counter();maxerr=0.;records=[]
 lock=read(P90/'ARENA_LOCK.json')
 for seed in ctx['plan']['seeds']:
  ev=load_eval(seed);hs=[];kinds=C.Counter();seen=set()
  for f in lock['files']:
   if f['seed']!=seed:continue
   p=P90/f['file'];assert sha(p)==f['sha256']
   for e in map(json.loads,gzip.open(p,'rt')):
    for r in e['FULL_G']['rows']:
     if r['arm']!='Q':continue
     key=(r['kind'],r['cap'],r.get('rescue90',{}).get('rescued',False))
     h=tuple(r['history'])
     if kinds[key]<12 and h not in seen:hs.append(list(h));seen.add(h);kinds[key]+=1
  with TeacherResident(ev,bin=T/'mcts_frozen90') as old,TeacherResident(ev) as new:
   e0=ev.rows
   for h in hs:
    a=search(old,h,'FULL_G',seed,ctx);t=search(new,h,'NATIVE_T',seed,ctx);c=search(new,h,'COMPACT_T',seed,ctx)
    n,f,e=compare(a,t,c,seed,ctx);maxerr=max(maxerr,e);counts['roots']+=1;counts['stages']+=n;counts['fallback']+=f
    counts['rescued']+=int(t.get('teacher91',{}).get('rescued',False));counts['nn']+=sum(r['actual_nn'] for r in (a,t,c))
    records.append(dict(history=h,seed=seed,kind=a['kind'],cap=a['cap'],nn=a['actual_nn'],rescued=t.get('teacher91',{}).get('rescued',False),native=t.get('geom89',{}),teacher=t.get('teacher91',{})))
   assert ev.rows-e0==sum(r['nn']*3 for r in records if r['seed']==seed)
 z=dict(counts=dict(counts),max_gain_error=maxerr,rows=records,binary=sha(T/'mcts_demo'),frozen=sha(T/'mcts_frozen90'))
 (D/'LIVE91.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print('LIVE91',counts,'maxerr',maxerr)
if __name__=='__main__':main()
