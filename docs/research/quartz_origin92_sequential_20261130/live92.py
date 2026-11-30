from paths92 import *
from common92 import setup,search,load_eval
from bridge92 import SequentialResident
from bridge91 import TeacherResident
from policy92 import prepared,run_path,geom_stop
import gzip,json,collections as C
def clean(s):return {k:v for k,v in s.items() if k!='seq92_state'}
def compare(a,b,c):
 for k in ('history','played','kind','cap','actual_nn','cache_receipt','votes','proof','nn','visits','terminal_leaves'):
  assert a.get(k)==b.get(k)==c.get(k),(k,a['history'])
 if 'prefix87' not in a:
  assert 'seq92' not in b and 'seq92' not in c and not a['seq92_python'];return 0,0,0.,0,0
 ss=a['prefix87']['trace'];tt=b['seq92']['trace'];dd=b['geom89']['decisions']
 assert ss==[clean(x) for x in b['prefix87']['trace']]
 assert b['seq92']==c['seq92'] and b['geom89']==c['geom89']
 assert c['prefix87']['paths']==ss[-1]['paths']
 assert c['prefix87']['trace']==[s for s,d in zip(b['prefix87']['trace'],dd) if not d['native']]
 assert len(tt)==len(a['seq92_python'])
 err=0.
 for x,y in zip(a['seq92_python'],tt):
  for k in ('k','base','basego','prev','before','after','go','move'):assert x[k]==y[k],(k,x,y)
  for k in ('gain','retain_gain','teacher_gain'):
   err=max(err,abs(x[k]-y[k]));assert err<1e-10
 return len(tt),sum(not x['native'] for x in tt),err,sum(x['after'] and not x['before'] for x in tt),int(tt[-1]['move']!=tt[-1]['base'])
def main():
 ctx=setup();m=read(D/'CANDIDATES92.json');name=m['native_arm'];g=m['candidates'][name];ct=C.Counter();maxerr=0.;records=[]
 for seed in ctx['plan']['seeds']:
  ev=load_eval(seed);hs=[];kinds=C.Counter();seen=set()
  for sp in ('TRAIN','HIST','RETAINED'):
   l=read(T/f'{sp}_LOCK.json')
   for f in l['files']:
    if f['seed']!=seed:continue
    p=T/f['file'];assert sha(p)==f['sha256']
    for ep in map(json.loads,gzip.open(p,'rt')):
     for r in ep['roots']:
      d=prepared(dict(r,episode='live'),ctx);j,a=run_path(g,d);k,b=geom_stop(d);key=(k,j,a!=d['rd'][str(j)]['a'])
      h=tuple(r['history'])
      if kinds[key]<12 and h not in seen:hs.append(list(h));seen.add(h);kinds[key]+=1
     for r in ep['zeros']:
      h=tuple(r['history']);key=(r['kind'],)
      if r['kind']!='COMMON_STAGE4' and kinds[key]<5 and h not in seen:hs.append(list(h));seen.add(h);kinds[key]+=1
  with TeacherResident(ev,bin=T/'mcts_frozen91') as old,SequentialResident(ev) as new:
   e0=ev.rows
   for h in hs:
    a=search(old,h,name,seed,ctx,m);t=search(new,h,'NATIVE_SEQ',seed,ctx,m);c=search(new,h,'COMPACT_SEQ',seed,ctx,m)
    n,f,e,act,ret=compare(a,t,c);maxerr=max(maxerr,e);ct['roots']+=1;ct['stages']+=n;ct['fallback']+=f;ct['activated']+=act;ct['retained']+=ret;ct['physical']+=a['actual_nn']+t['actual_nn']+c['actual_nn']
    records.append(dict(seed=seed,history=h,nn=a['actual_nn'],k=a['cap'],trace=t.get('seq92',{}),kind=a['kind']))
   assert ev.rows-e0==3*sum(r['nn'] for r in records if r['seed']==seed)
 z=dict(counts=dict(ct),max_gain_error=maxerr,arm=name,rows=records,binary=sha(T/'mcts_native92'),frozen=sha(T/'mcts_frozen91'))
 (D/'LIVE92.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n');print('LIVE92',ct,'maxerr',maxerr,'arm',name,flush=True)
if __name__=='__main__':main()
