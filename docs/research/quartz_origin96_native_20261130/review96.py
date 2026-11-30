"""Post-arena source/receipt, unseen mutation differential, and proposal-lineage review."""
from paths96 import *
from arena96 import check,NN_NATIVE
from native96 import *
from data95 import lines
import weights95 as mh,fit95
import collections as C,random,gzip,statistics,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def worker(arg):
 seed,jobs=arg;p,mods,m,rp,hm,fz=check();ev=old.load_eval(seed);ctx=old.nn_setup();ct=C.Counter()
 path=RUN/f'REVIEW_{seed}.jsonl.gz';assert not path.exists()
 with Resident96(ev,bin=NATIVE96) as s,old.SequentialResident(ev,bin=old.NATIVE) as ref,gzip.open(path,'wt',compresslevel=3) as f:
  for arm,h,expected in jobs:
   mod=mods[arm];q=s.option96(list(h),seed,arm,ctx,mod,True);r=old.nn_move(ref,list(h),'OPTIONS',seed,ctx,dict(m,nn=mod));rr=r['receipt']
   native=[q[k] for k in ('move','physical_nn','visits','cap','kind')]
   reference=[r[k] for k in ('move','calls','visits','cap','route')]
   assert native==reference==expected,(seed,arm,h,native,reference,expected)
   assert q['cache_receipt']==rr['cache_receipt']
   tt=q.get('options96',{}).get('trace',[]);uu=r['trace'];ss=q.get('prefix87',{}).get('trace',[]);rs=rr.get('prefix87',{}).get('trace',[])
   assert ss==rs and len(tt)==len(uu)==len(rs)
   for t,u,v in zip(tt,uu,rs):
    assert all(t[k]==u[k] for k in ('k','move','go','target','physical')) and t['base']==old.base_decision(v,seed,ctx)[1]
   ct.update(roots=1,calls=q['physical_nn']+r['calls'],stages=len(tt),native=sum(t['native'] for t in tt));ct[arm]+=1
   f.write(json.dumps(dict(seed=seed,arm=arm,history=h,expected=expected,native=native,reference=reference,trace=tt),separators=(',',':'))+'\n')
  assert ev.rows==s.checked+ref.checked==ct['calls']
 print('UNSEEN_MUTANTS',seed,dict(ct),flush=True)
 return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def main():
 p,mods,m,rp,hm,fz=check();l=read(D/'ARENA_LOCK.json');a=read(D/'AUDIT96.json');st=read(D/'STATS96.json')
 assert a['lock']==sha(D/'ARENA_LOCK.json') and st['audit']==sha(D/'AUDIT96.json')
 assert not any(x['mismatches'] for x in a['differentials'].values())
 jobs=C.defaultdict(dict)
 for f in l['files']:
  src=D/'evidence'/f['file'];assert sha(src)==f['sha256']
  if f['lane']!='NN':continue
  for g in lines(src):
   if g['arm'] not in ('MUT0','MUT1'):continue
   for r in g['rows']:
    if r['arm']!=g['arm']:continue
    key=(r['arm'],tuple(r['history']));v=[r[k] for k in ('move','calls','visits','cap','route')]
    assert key not in jobs[g['seed']] or jobs[g['seed']][key]==v
    jobs[g['seed']][key]=v
 with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as ex:
  fs=list(ex.map(worker,[(s,[(arm,h,v) for (arm,h),v in sorted(j.items())]) for s,j in sorted(jobs.items())]))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['roots']==sum(map(len,jobs.values()))
 # Exact replay of weighted mutation generation, with frozen C02 state.
 mt=read(D/'MUTATION96.json');prev=read(P95/'FIT95.json');assert mt['parent_fit']==sha(P95/'FIT95.json')
 state=read(D/'MATHHARNESS96.json');before=read(P95/'MATHHARNESS95.json')
 assert state['origin96_parent']==sha(P95/'MATHHARNESS95.json')
 c2=next(z for z in state['history'] if z['stage']=='96:C02')
 assert c2['multiplicity']==mt['bank']==before['bank']
 bank=mt['bank'];tokens=[g for g in mh.TOKENS for _ in range(bank[g])];names=sorted(prev['cv']);pop=[prev['cv'][n]['genes'] for n in names]
 fam=sorted(prev['cv'][names[0]]['family']);sc={i:[prev['cv'][a]['family'][f] for f in fam] for i,a in enumerate(names)}
 seen={tuple(x['spec'].values()) for x in prev['cv'].values()};rng=random.Random(202611309603);children=[]
 for par in sorted(names,key=lambda n:(prev['cv'][n]['net'],n))[:2]:
  pg=prev['cv'][par]['genes'];ps=prev['cv'][par]['spec']
  for it in range(1,10001):
   partner=fit95._lexicase(pop,sc,rng);g=fit95._mutate(fit95._cross(pg,partner,rng,5),rng,tokens,5)
   spec=fit95.compile_genes(g);key=tuple(spec.values());keep=set(spec.values())&set(ps.values())&set(pg)&set(g)
   if key not in seen and keep:
    seen.add(key);children.append(dict(id='MUT'+str(len(children)),parent=par,partner=names[pop.index(partner)],genes=g,spec=spec,inherited=sorted(keep),attempt=it));break
  else:raise AssertionError('mutation replay exhausted')
 assert children==mt['children']
 # Reconstruct NN fresh evidence independently from family utility.
 e=state['evidence'][-1];assert e['id']=='96:fresh_arena:'+a['lock']
 assert e['before']==before['masses'];spec={arm:mods[name]['spec'] for arm,name in NN_NATIVE.items()};fd=a['families']['NN']
 for t,v in e['credits'].items():
  yes=[arm for arm,x in spec.items() if t in x.values()];no=[arm for arm in spec if arm not in yes]
  assert yes==v['yes'] and no==v['no']
  d=[statistics.mean(fd[arm][f]['utility'] for arm in yes)-statistics.mean(fd[arm][f]['utility'] for arm in no) for f in sorted(fd['M3_NATIVE'])]
  assert len(d)==v['families'] and abs(statistics.mean(d)-v['mean'])<1e-12
 trial=dict(masses=before['masses'].copy(),evidence=[])
 mh.update(trial,e['id'],e['credits']);assert trial['masses']==state['masses'] and mh.bank(trial)==state['bank']
 # Family identity: historical labels and prior arena do not overlap new holdout.
 rows=fit95.getdata();canon=lambda x:tuple(json.loads(x) if isinstance(x,str) else x)
 h={canon(r['family']) for r in rows};new={canon(r['family']) for r in p['nn']};prevfam={canon(r['family']) for r in read(P95/'PLAN95.json')['nn']}
 assert len(new)==32 and not h&new and not prevfam&new
 rapdev={r['family'] for r in p['rapfi'] if r['split']=='DEV'};raparena={r['family'] for r in p['rapfi'] if r['split']=='ARENA'}
 assert len(rapdev)==len(raparena)==16 and not rapdev&raparena
 # All raw stage locks verified again.
 for name in ('RAPDEV_LOCK.json','PARITY_LOCK.json','ARENA_LOCK.json'):
  for z in read(D/name)['files']:assert sha(D/'evidence'/z['file'])==z['sha256']
 assert sha(D/'evidence/TIMING.jsonl.gz')==read(D/'TIMING96.json')['raw']
 for f,hsh in read(D/'BINARY96.json')['source'].items():assert sha(ROOT/f)==hsh
 dump(D/'REVIEW96.json',dict(files=fs,counts=dict(ct),mutation_replays=len(children),weight_tokens=len(e['credits']),historic_families=len(h),fresh_families=len(new),source=sha(Path(__file__)),scope='same-context differential of every distinct fresh mutant own root, deterministic lineage and hashes; no independent reviewer'))
 print('REVIEW_OK',dict(ct),'tokens',len(e['credits']),'mutations',len(children),flush=True)
if __name__=='__main__':main()
