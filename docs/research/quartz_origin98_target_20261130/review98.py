from paths98 import *
from arena98 import check,COMPILED
from native98 import *
from data95 import lines
import fit98,fit95,weights95 as mh,weights98 as ww
import collections as C,subprocess,gzip,multiprocessing as mp,statistics
from concurrent.futures import ProcessPoolExecutor
def worker(arg):
 seed,jobs=arg;p,m,rp,hm,mods,mods96,rm,fz=check();ev=old.load_eval(seed);ctx=old.nn_setup();ct=C.Counter();path=RUN/f'REVIEW_{seed}.jsonl.gz';assert not path.exists()
 with Resident98(ev,bin=NATIVE98) as s,old.SequentialResident(ev,bin=old.NATIVE) as ref,gzip.open(path,'wt',compresslevel=3) as f:
  for arm,h,exp in jobs:
   q=s.challenge98(list(h),seed,arm,ctx,mods[arm],True);z=reference(ref,list(h),seed,ctx,mods[arm])
   u=[q[k] for k in ('move','actual_nn','visits','cap','kind')];v=[z[k] for k in ('move','actual_nn','visits','cap','kind')]
   assert u==v==exp and q['cache_receipt']==z['cache_receipt']
   tt=q.get('options96',{}).get('trace',[]);rr=z['trace98'];ss=q.get('prefix87',{}).get('trace',[]);rs=z.get('prefix87',{}).get('trace',[])
   assert ss==rs and len(tt)==len(rr)==len(ss)
   for t,r in zip(tt,rr):assert all(t[k]==r[k] for k in ('k','base','move','go','target','physical'))
   ct.update(roots=1,calls=q['actual_nn']+z['actual_nn'],stages=len(tt),native=sum(t['native'] for t in tt))
   f.write(json.dumps(dict(seed=seed,arm=arm,history=h,expected=exp,actual=u,reference=v,trace=tt),separators=(',',':'))+'\n')
  assert ev.rows==s.checked+ref.checked==ct['calls']
 print('REVIEW98',seed,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def main():
 p,m,rp,hm,mods,mods96,rm,fz=check();l=read(D/'ARENA_LOCK.json');a=read(D/'AUDIT98.json');st=read(D/'STATS98.json');te=read(D/'TELESCOPE98.json')
 assert a['lock']==sha(D/'ARENA_LOCK.json') and st['audit']==sha(D/'AUDIT98.json') and te['arena']==sha(D/'ARENA_LOCK.json')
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
 fit=read(D/'FIT98.json');state=read(ww.P);par=read(P97/'MATHHARNESS97.json')
 assert state['origin98_parent']==sha(P97/'MATHHARNESS97.json')
 b=Path.home()/'Dropbox/personal_projects/quartz_origin98_target_backups';ledger=[json.loads(x) for x in (b/'STAGES.jsonl').read_text().splitlines()]
 c2=next(x for x in ledger if x['stage']=='C02');raw=subprocess.check_output(['git','show',c2['commit']+':'+str(ww.P.relative_to(ROOT))],cwd=ROOT)
 assert hashlib.sha256(raw).hexdigest()==fit['weight_sha_before']==c2['weights'];before=json.loads(raw);spec,children=fit98.make_specs(before)
 assert spec==fit['specs'] and children==fit['children'] and before['bank']==fit['bank']
 trial=dict(masses=par['masses'].copy(),evidence=[]);new=state['evidence'][len(par['evidence']):];assert len(new)==2
 for e in new:
  assert e['before']==trial['masses'];mh.update(trial,e['id'],e['credits']);assert trial['masses']==e['after']
 assert trial['masses']==state['masses'] and mh.bank(trial)==state['bank']
 for t,z in new[0]['credits'].items():assert z==fit['credit'][t]
 for t,z in new[1]['credits'].items():
  f=a['families']['NN'];v=[statistics.mean(f[k][j]['utility'] for k in z['yes'])-statistics.mean(f[k][j]['utility'] for k in z['no']) for j in sorted(f['C0'])]
  assert abs(statistics.mean(v)-z['mean'])<1e-12
 canon=lambda x:tuple(json.loads(x) if isinstance(x,str) else x)
 h={canon(r['family']) for r in fit95.getdata()};df={canon(j['family']) for j in p['nn'] if j['split']=='DEV'};af={canon(j['family']) for j in p['nn'] if j['split']=='ARENA'}
 assert not h&df and not h&af and not df&af and len(df)==len(af)==24
 rdev={j['family'] for j in p['rapfi'] if j['split']=='DEV'};ra={j['family'] for j in p['rapfi'] if j['split']=='ARENA'};assert len(rdev)==12 and len(ra)==16 and not rdev&ra
 for n in ('DEV_LOCK98.json','TARGETDEV_LOCK98.json','ARENA_LOCK.json','TELESCOPE98.json'):
  for q in read(D/n)['files']:assert sha(D/'evidence'/q['file'])==q['sha256']
 assert sha(COMPILED)==read(D/'BINARY98_COMPILED.json')['sha256'] and sha(ROOT/'src/mcts_server/rapfi_k36.rs')==read(D/'BINARY98_COMPILED.json')['source']
 dump(D/'REVIEW98.json',dict(files=fs,counts=dict(ct),mutations=len(children),weight_updates=len(new),fresh_families=len(af),source=sha(Path(__file__)),scope='all distinct fresh NN challenger own-root reference comparisons, same-context review; not native subagent'))
 print('REVIEW98_OK',dict(ct),'mutations',len(children),'NN evidence',len(new),flush=True)
if __name__=='__main__':main()
