"""Union of complete G and T own trajectories. Exact reference-specific continuations."""
from paths91 import *
from common91 import setup,search,play,cont,root_choices,load_eval,teacher_gate
from bridge91 import TeacherResident
import json,gzip,collections as C,random,sys,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def contrast(r,name,mode):
 x,y=r['choices'][name],r['choices']['GEOM']
 a,b=r['cont'][str(x['a'])][mode],r['cont'][str(y['a'])][mode]
 return [a['payoff']-b['payoff'],x['nn']-y['nn']+a['own_nn']-b['own_nn']]
def episode(s,ev,j,seed,color,ctx,split,old=None):
 e0=ev.rows;g=play(s,ev,j['opening'],color,'COMPACT_GEOM',seed,ctx);t=play(s,ev,j['opening'],color,'COMPACT_T',seed,ctx)
 if old:
  for x,y in [(g,old['GEOM']),(t,old['FULL_G'])]:
   assert all(x[k]==y[k] for k in ('history','payoff','own_nn','nn'))
   assert all(all(a[k]==b[k] for k in ('played','cap','actual_nn','cache_receipt')) for a,b in zip(x['rows'],y['rows']))
 union={}
 for tag,v in [('G',g),('T',t)]:
  for r in v['rows']:
   if r['arm']=='Q':union.setdefault(tuple(r['history']),{})[tag]=r
 roots=[];zeros=[];program=0;cn=0;extra=0;games=2;np=0
 for hh,occ in union.items():
  h=list(hh);v=next(iter(occ.values()))
  if 'geom89' not in v:
   if len(occ)==1:
    q=search(s,h,'COMPACT_T' if 'G' in occ else 'COMPACT_GEOM',seed,ctx);extra+=q['actual_nn']
   else:q=occ['T']
   assert q['played']==v['played'] and q['actual_nn']==v['actual_nn']==0 and q['kind']==v['kind']
   zeros.append(dict(history=h,occ=sorted(occ),move=v['played'],kind=v['kind'],nn=0));continue
  start=ev.rows;rr,dd=s.early(h,lambda x:(x['k']<4,x['incumbent']));program+=rr['actual_nn']
  ss={str(z['k']):z for z in rr['prefix87']['trace']};assert set(ss)=={'0','1','2','4'}
  choices=root_choices(ss,seed,ctx);a=choices['GEOM'];z=choices['FULL_G']
  for tag,r in occ.items():
   ch=a if tag=='G' else z
   assert (r['cap'],r['played'],r['actual_nn'])==(ch['k'],ch['a'],ch['nn']),(h,tag)
  if a['k']==4:
   assert (a['k'],a['a'],a['nn'])==(z['k'],z['a'],z['nn'])
   zeros.append(dict(history=h,occ=sorted(occ),move=a['a'],nn=a['nn'],kind='COMMON_STAGE4',program_nn=rr['actual_nn']));continue
  native={}
  if split in ('TRAIN','TEST','SMOKE'):
   order=ctx['children91'].copy();random.Random(91+seed*100000+j['id']*100+len(h)).shuffle(order)
   for name in order:
    v=search(s,h,name,seed,ctx);program+=v['actual_nn'];np+=1
    assert v['played'] in ss['4']['safe'];choices[name]=dict(k=v['cap'],a=v['played'],nn=v['actual_nn']);native[name]=v
  con={}
  for a0 in sorted({x['a'] for x in choices.values()}):
   con[str(a0)]={mode:cont(s,ev,h,a0,mode,seed,ctx) for mode in ctx['plan']['continuations']}
   cn+=sum(x['nn'] for x in con[str(a0)].values());games+=len(con[str(a0)])
  r=dict(family=json.dumps(j['family'],separators=(',',':')),job_id=j['id'],seed=seed,color=color,geometry=j['geometry'],history=h,occ=sorted(occ),source=split,stages=ss,choices=choices,cont=con,prefix=rr,native=native,collection_nn=ev.rows-start)
  r['contrasts']={mode:{n:contrast(r,n,mode) for n in choices if n!='GEOM'} for mode in ctx['plan']['continuations']}
  roots.append(r)
 lhs=100*(t['payoff']-g['payoff'])-(t['own_nn']-g['own_nn'])
 sums={tag:sum(100*r['contrasts'][mode]['FULL_G'][0]-r['contrasts'][mode]['FULL_G'][1] for r in roots if tag in r['occ']) for tag,mode in [('G','FULL_G'),('T','GEOM')]}
 assert lhs==sums['G']==sums['T'],(j,seed,color,lhs,sums)
 actual=ev.rows-e0;assert actual==g['nn']+t['nn']+program+cn+extra
 return dict(job=j,seed=seed,color=color,base_game=g,teacher_game=t,roots=roots,zeros=zeros,telescope=dict(lhs=lhs,**sums),counts=dict(episodes=1,roots=len(roots),zeros=len(zeros),G_turns=sum('G' in q['occ'] for q in roots+zeros),T_turns=sum('T' in q['occ'] for q in roots+zeros),program_nn=program,continuation_nn=cn,game_nn=g['nn']+t['nn'],verification_nn=extra,physical=actual,games=games,continuations=games-2,native_programs=np))
def oldrows(seed):
 out={};lock=read(P90/'ARENA_LOCK.json')
 for f in lock['files']:
  if f['seed']!=seed:continue
  p=P90/f['file'];assert sha(p)==f['sha256']
  for e in map(json.loads,gzip.open(p,'rt')):
   a=e['GEOM'];key=(a['job']['id'],a['color']);assert key not in out;out[key]=dict(GEOM=a,FULL_G=e['FULL_G'])
 return out
def worker(arg):
 sp,seed,i,jobs=arg;ctx=setup();ev=load_eval(seed);f=T/f'{sp}_{seed}_{i}.jsonl.gz';assert not f.exists();ct=C.Counter();old=oldrows(seed) if sp=='HIST' else {}
 with TeacherResident(ev) as s,gzip.open(f,'wt',compresslevel=3) as out:
  for j in jobs:
   for c in j['color_order']:
    z=episode(s,ev,j,seed,c,ctx,sp,old.get((j['id'],c)));ct.update(z['counts']);out.write(json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');out.flush()
  assert ev.rows==s.checked==ct['physical'];ct['feature_rows']=s.checked;ct['leaf_rows']=s.deep
 print(sp,seed,i,dict(ct),flush=True);return dict(file=f.name,seed=seed,shard=i,sha256=sha(f),counts=dict(ct))
def run(sp):
 p=read(D/'PLAN91.json')
 if sp=='SMOKE':js=[dict(id=99999,opening=[0,8,25,40],family=[0,8,25,40],geometry='whole',split=sp,color_order=[1,-1])];fs=[worker((sp,101,0,js))]
 else:
  js=p['hist_jobs'] if sp=='HIST' else [j for j in p['jobs'] if j['split']==sp]
  assert sp in ('HIST','TRAIN','TEST') and js
  with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,[(sp,s,i,js[i::2]) for s in p['seeds'] for i in range(2)]))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['episodes']==len(js)*2*(1 if sp=='SMOKE' else len(p['seeds']))
 lock=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN91.json'),ga=sha(D/'GA91.json'),binary=sha(T/'mcts_demo'),runner=sha(D/'collect91.py'),common=sha(D/'common91.py'),bridge=sha(D/'bridge91.py'))
 (T/f'{sp}_LOCK.json').write_text(json.dumps(lock,indent=2,sort_keys=True)+'\n')
 print(sp,'TOTAL',dict(ct),flush=True)
if __name__=='__main__':run(sys.argv[1])
