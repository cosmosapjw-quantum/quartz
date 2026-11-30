"""Recheck every reached distinct retained own-state, old native IDs, weight and family lineage."""
from paths97 import *
from arena97 import check
from native97 import *
from data95 import lines
import arena96 as prev,fit97,weights95 as mh,weights97 as ww
import collections as C,gzip,multiprocessing as mp,statistics,subprocess
from concurrent.futures import ProcessPoolExecutor
def worker(arg):
 seed,jobs=arg;p,mods96,mods,m,rp,hm,fz=check();ev=old.load_eval(seed);ctx=old.nn_setup();ct=C.Counter()
 path=RUN/f'REVIEW_{seed}.jsonl.gz';assert not path.exists()
 with Resident97(ev,bin=NATIVE97) as s,old.SequentialResident(ev,bin=old.NATIVE) as ref,prev.Resident96(ev,bin=prev.NATIVE96) as a,prev.Resident96(ev,bin=NATIVE97) as b,gzip.open(path,'wt',compresslevel=3) as f:
  for arm,h,expected in jobs:
   q=s.retain97(list(h),seed,arm,ctx,mods[arm],True);z=reference(ref,list(h),seed,ctx,mods[arm])
   u=[q[k] for k in ('move','actual_nn','visits','cap','kind')];v=[z[k] for k in ('move','actual_nn','visits','cap','kind')]
   assert u==v==expected,(seed,arm,h,u,v,expected)
   assert q['cache_receipt']==z['cache_receipt']
   tt=q.get('options96',{}).get('trace',[]);rr=z['trace97'];ss=q.get('prefix87',{}).get('trace',[]);rs=z.get('prefix87',{}).get('trace',[])
   assert ss==rs and len(tt)==len(rr)==len(ss)
   for t,r in zip(tt,rr):assert all(t[k]==r[k] for k in ('k','base','move','go','target','physical'))
   ct.update(roots=1,calls=q['actual_nn']+z['actual_nn'],stages=len(tt),native=sum(t['native'] for t in tt))
   f.write(json.dumps(dict(seed=seed,arm=arm,history=h,expected=expected,actual=u,reference=v,trace=tt),separators=(',',':'))+'\n')
  # Same paid state in old and new binaries for every earlier registered model.
  hs=sorted({h for arm,h,e in jobs if e[1]>0})[:8]
  for h in hs:
   for name,mod in mods96.items():
    x=a.option96(list(h),seed,name,ctx,mod,True);y=b.option96(list(h),seed,name,ctx,mod,True)
    assert all(x[k]==y[k] for k in ('move','actual_nn','visits','cap','kind','cache_receipt','prefix87','options96'))
    ct['legacy_pairs']+=1;ct['calls']+=x['actual_nn']+y['actual_nn']
  assert ev.rows==s.checked+ref.checked+a.checked+b.checked==ct['calls']
 print('REVIEW97',seed,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def main():
 p,mods96,mods,m,rp,hm,fz=check();l=read(D/'ARENA_LOCK.json');a=read(D/'AUDIT97.json');st=read(D/'STATS97.json');te=read(D/'TELESCOPE97.json')
 assert a['lock']==sha(D/'ARENA_LOCK.json') and st['audit']==sha(D/'AUDIT97.json') and te['arena']==sha(D/'ARENA_LOCK.json')
 jobs=C.defaultdict(dict)
 for f in l['files']:
  src=D/'evidence'/f['file'];assert sha(src)==f['sha256']
  if f['lane']!='NN':continue
  for g in lines(src):
   if g['arm'] not in mods:continue
   for r in g['rows']:
    if r['arm']!=g['arm']:continue
    k=(r['arm'],tuple(r['history']));v=[r[k] for k in ('move','calls','visits','cap','route')]
    assert k not in jobs[g['seed']] or jobs[g['seed']][k]==v
    jobs[g['seed']][k]=v
 with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,[(s,[(arm,h,v) for (arm,h),v in sorted(j.items())]) for s,j in sorted(jobs.items())]))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['roots']==sum(map(len,jobs.values()))
 fit=read(D/'FIT97.json');state=read(ww.P);par=read(P96/'MATHHARNESS96.json')
 assert state['origin97_parent']==sha(P96/'MATHHARNESS96.json')
 # Verify mutation draw against the published C02 exact state.
 bk=Path.home()/'Dropbox/personal_projects/quartz_origin97_retain_backups'
 ledger=[json.loads(x) for x in (bk/'STAGES.jsonl').read_text().splitlines()]
 c2=next(x for x in ledger if x['stage']=='C02');raw=subprocess.check_output(['git','show',c2['commit']+':'+str(ww.P.relative_to(ROOT))],cwd=ROOT)
 assert hashlib.sha256(raw).hexdigest()==fit['weight_sha_before']==c2['weights']
 prior=json.loads(raw);spec,children=fit97.make_specs(prior);assert spec==fit['specs'] and children==fit['children'] and prior['bank']==fit['bank']
 trial=dict(masses=par['masses'].copy(),evidence=[]);new=state['evidence'][len(par['evidence']):]
 assert len(new)==2
 for e in new:
  assert e['before']==trial['masses'];mh.update(trial,e['id'],e['credits']);assert trial['masses']==e['after']
 assert trial['masses']==state['masses'] and mh.bank(trial)==state['bank']
 for t,z in new[0]['credits'].items():assert z==fit['credit'][t]
 for t,z in new[1]['credits'].items():
  assert z['mean']==0. and all(a['families']['NN'][x][f]['utility']==a['families']['NN']['COMPACT_GEOM'][f]['utility'] for x in mods for f in a['families']['NN'][x])
 h,dev=fit97.load();canon=lambda x:tuple(json.loads(x) if isinstance(x,str) else x)
 oldfam={canon(r['family']) for r in h};df={canon(r['family']) for r in dev};af={canon(j['family']) for j in p['nn'] if j['split']=='ARENA'}
 assert not oldfam&df and not oldfam&af and not df&af and len(af)==32
 rdev={j['family'] for j in p['rapfi'] if j['split']=='DEV'};ra={j['family'] for j in p['rapfi'] if j['split']=='ARENA'};assert len(rdev)==12 and len(ra)==16 and not rdev&ra
 for n in ('DEV_LOCK97.json','PARITY97.json','ARENA_LOCK.json','TELESCOPE97.json'):
  for q in read(D/n)['files']:assert sha(D/'evidence'/q['file'])==q['sha256']
 assert sha(D/'evidence'/'DEVTIME97.jsonl.gz')==read(D/'DEVTIME97.json')['raw']
 for f,d in read(D/'BINARY97.json')['source'].items():assert sha(ROOT/f)==d
 dump(D/'REVIEW97.json',dict(files=fs,counts=dict(ct),mutations=len(children),weight_updates=len(new),fresh_families=len(af),source=sha(Path(__file__)),scope='all distinct fresh retained own-root contexts and 96 legacy IDs on sampled paid states; same-context independent implementation, no native subagent'))
 print('REVIEW_OK',dict(ct),'mutations',len(children),'NN weight evidence',len(new),flush=True)
if __name__=='__main__':main()
