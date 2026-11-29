"""Complete GEOM occupancy, matched first-action terminal branches, exact dual PDL."""
from paths90 import D,T,read,sha
from common90 import frozen_inputs,search,play,continuation,root_choices,load_eval
from bridge90 import CompactResident
import sys,json,gzip,random,collections as C,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

def contrast(r,name,mode):
 x,y=r['choices'][name],r['choices']['GEOM']
 a,b=r['cont'][str(x['a'])][mode],r['cont'][str(y['a'])][mode]
 return dict(d=a['payoff']-b['payoff'],n=x['nn']-y['nn']+a['own_nn']-b['own_nn'])

def episode(s,ev,j,seed,color,ctx,split):
 e0=ev.rows;g=play(s,ev,j['opening'],color,'NATIVE_GEOM',seed,ctx)
 f=play(s,ev,j['opening'],color,'FULL_G',seed,ctx)
 roots=[];zeros=[];program=0;cn=0;extra=0;games=2
 for row in g['rows']:
  if row['arm']!='Q':continue
  h=row['history']
  if 'geom89' not in row:
   q=search(s,h,'FULL_G',seed,ctx);extra+=q['actual_nn']
   assert q['played']==row['played'] and q['actual_nn']==row['actual_nn']==0 and q['kind']==row['kind']
   zeros.append(dict(history=h,kind=row['kind'],move=row['played'],nn=0));continue
  root_n0=ev.rows
  rr,dd=s.early(h,lambda z:(z['k']<4,z['incumbent']));program+=rr['actual_nn']
  ss={str(z['k']):z for z in rr['prefix87']['trace']};assert set(ss)=={'0','1','2','4'}
  choices=root_choices(ss,seed,ctx);base=choices['GEOM']
  assert (base['k'],base['a'],base['nn'])==(row['cap'],row['played'],row['actual_nn'])
  assert row['prefix87']['trace']==rr['prefix87']['trace'][:len(row['prefix87']['trace'])]
  if base['k']==4:
   assert choices['FULL_G']['a']==base['a'] and choices['FULL_G']['nn']==base['nn']
   zeros.append(dict(history=h,kind='COMMON_STAGE4',move=base['a'],nn=base['nn']));continue
  native_receipts={}
  # The same six native mutations are measured in every root split; models cannot use TEST outcomes.
  order=ctx['children'].copy();random.Random(2026113090+seed*10000+j['id']*100+len(h)).shuffle(order)
  for name in order:
   q=search(s,h,name,seed,ctx);program+=q['actual_nn']
   assert q['played'] in ss['4']['safe']
   choices[name]=dict(k=q['cap'],a=q['played'],nn=q['actual_nn'])
   native_receipts[name]=q
  cont={}
  for a in sorted({v['a'] for v in choices.values()}):
   cont[str(a)]={mode:continuation(s,ev,h,a,mode,seed,ctx) for mode in ctx['plan']['continuation']}
   cn+=sum(v['nn'] for v in cont[str(a)].values());games+=len(cont[str(a)])
  r=dict(family=json.dumps(j['family'],separators=(',',':')),job_id=j['id'],seed=seed,color=color,
   history=h,stages=ss,choices=choices,cont=cont,full_prefix_receipt=rr,native_receipts=native_receipts,
   collection_nn=ev.rows-root_n0,label_nn=sum(z['nn'] for modes in cont.values() for z in modes.values()))
  r['contrasts']={mode:{name:contrast(r,name,mode) for name in choices if name!='GEOM'} for mode in ctx['plan']['continuation']}
  roots.append(r)
 lhs=100*(f['payoff']-g['payoff'])-(f['own_nn']-g['own_nn'])
 sums={mode:sum(100*r['contrasts'][mode]['FULL_G']['d']-r['contrasts'][mode]['FULL_G']['n'] for r in roots) for mode in ctx['plan']['continuation']}
 assert lhs==sums['FULL_G'],dict(job=j['id'],seed=seed,color=color,lhs=lhs,sums=sums)
 actual=ev.rows-e0;assert actual==g['nn']+f['nn']+program+cn+extra
 return dict(job=j,seed=seed,color=color,family=json.dumps(j['family'],separators=(',',':')),
  base_game=g,full_game=f,roots=roots,zero_contributions=zeros,
  telescope=dict(lhs_int=lhs,rhs_int=sums['FULL_G'],surrogate_int=sums),
  counts=dict(episodes=1,roots=len(roots),zero_roots=len(zeros),program_nn=program,continuation_nn=cn,
   game_nn=g['nn']+f['nn'],verification_nn=extra,physical=actual,games=games,
   continuations=games-2,native_programs=sum(len(r['native_receipts']) for r in roots)))

def worker(arg):
 split,seed,i,jobs=arg;ctx=frozen_inputs();ev=load_eval(seed);path=T/f'{split}_{seed}_{i}.jsonl.gz'
 assert not path.exists(),path
 ct=C.Counter()
 with CompactResident(ev) as s,gzip.open(path,'wt',compresslevel=3) as out:
  for j in jobs:
   for color in j['color_order']:
    z=episode(s,ev,j,seed,color,ctx,split);ct.update(z['counts'])
    out.write(json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');out.flush()
  assert ev.rows==s.checked==ct['physical'];ct['checked_features']=s.checked;ct['leaf_features']=s.deep
 print(split,seed,i,dict(ct),flush=True)
 return dict(file=path.name,sha256=sha(path),counts=dict(ct),seed=seed,shard=i)

def main(split):
 p=read(D/'PLAN90.json')
 if split=='SMOKE':
  jobs=[dict(id=10000,opening=[0,8,25,40],family=[0,8,25,40],geometry='smoke',split='SMOKE',color_order=[1,-1])]
  fs=[worker((split,101,0,jobs))]
 else:
  assert split in ('TRAIN','CAL','TEST')
  jobs=[j for j in p['jobs'] if j['split']==split]
  args=[(split,seed,i,jobs[i::2]) for seed in p['seeds'] for i in range(2)]
  with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 ct=C.Counter()
 for x in fs:ct.update(x['counts'])
 assert ct['episodes']==len(jobs)*2*(1 if split=='SMOKE' else len(p['seeds']))
 lock=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN90.json'),ga=sha(D/'GA90.json'),binary=sha(T/'mcts_demo'),
  runner=sha(D/'collect90.py'),common=sha(D/'common90.py'),bridge=sha(D/'bridge90.py'))
 (T/f'{split}_LOCK.json').write_text(json.dumps(lock,indent=2,sort_keys=True)+'\n')
 print(split,'TOTAL',dict(ct),flush=True)
if __name__=='__main__':main(sys.argv[1])
