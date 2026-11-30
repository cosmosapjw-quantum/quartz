"""All observed stages; exact retained action labels, no repeated physical work counted as new."""
from paths92 import *
from common92 import *
from bridge91 import TeacherResident
import json,gzip,collections as C,sys,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def data_root(s,ev,h,ss,seed,j,color,occ,ctx,source,old=None):
 rd=stage_reads(ss,seed,ctx);k=initial_stop(rd);g=dict(k=k,a=rd[str(k)]['a'],nn=rd[str(k)]['nn'])
 t=full_teacher(ss,seed,ctx);choices=dict(GEOM=g,FULL_G=t)
 if old:
  for name in choices:
   assert all(choices[name][key]==old['choices'][name][key] for key in ('k','a','nn'))
  assert old['seed']==seed and old['history']==h and old['color']==color
 actions=sorted({x['a'] for x in rd.values()});con={};new=oldcost=0;reused=[];ng=0
 for a in actions:
  if old and str(a) in old['cont']:
   con[str(a)]=old['cont'][str(a)];assert set(con[str(a)])==set(ctx['plan']['continuations'])
   reused.append(a);oldcost+=sum(x['nn'] for x in con[str(a)].values())
  else:
   con[str(a)]={mode:fixed_cont(s,ev,h,a,mode,seed,ctx) for mode in ctx['plan']['continuations']}
   new+=sum(x['nn'] for x in con[str(a)].values());ng+=len(con[str(a)])
  for mode,x in con[str(a)].items():assert x['forced']==a and x['mode']==mode and x['color']==color
 return dict(family=json.dumps(j['family'],separators=(',',':')),job_id=j['id'],geometry=j['geometry'],seed=seed,color=color,history=h,occ=sorted(occ),source=source,stages=ss,readouts=rd,choices=choices,cont=con,reused=reused,reused_nn=oldcost,new_nn=new,new_games=ng)
def check_identity(ep):
 g,t=ep['games']['G'],ep['games']['T']
 lhs=100*(t['payoff']-g['payoff'])-(t['own_nn']-g['own_nn']);sums={}
 for tag,mode in [('G','FULL_G'),('T','GEOM')]:
  a=0
  for r in ep['roots']:
   if tag not in r['occ']:continue
   x,y=r['choices']['FULL_G'],r['choices']['GEOM'];u,v=r['cont'][str(x['a'])][mode],r['cont'][str(y['a'])][mode]
   a+=100*(u['payoff']-v['payoff'])-(x['nn']-y['nn']+u['own_nn']-v['own_nn'])
  sums[tag]=a
 assert lhs==sums['G']==sums['T'],(ep['job'],lhs,sums)
 return dict(lhs=lhs,**sums)
def new_episode(s,ev,j,seed,color,ctx,source,old=None):
 e0=ev.rows
 if old is None:
  games={a:play(s,ev,j['opening'],color,n,seed,ctx) for a,n in [('G','COMPACT_GEOM'),('T','COMPACT_T'),('P','PROBE1')]}
  game_nn=sum(x['nn'] for x in games.values());new_games=len(games)
 else:games=dict(G=old['COMPACT_GEOM'],T=old['COMPACT_T']);game_nn=0;new_games=0
 union={}
 for tag,g in games.items():
  for r in g['rows']:
   if r['arm']=='Q':union.setdefault(tuple(r['history']),{})[tag]=r
 roots=[];zeros=[];prefix_nn=verify_nn=0
 for hh,occ in union.items():
  h=list(hh);v=next(iter(occ.values()))
  if 'prefix87' not in v:
   assert all((r['played'],r['actual_nn'],r['kind'])==(v['played'],0,v['kind']) for r in occ.values())
   if not ('G' in occ and 'T' in occ):
    q=search(s,h,'COMPACT_T' if 'G' in occ else 'COMPACT_GEOM',seed,ctx);verify_nn+=q['actual_nn'];assert (q['played'],q['actual_nn'],q['kind'])==(v['played'],0,v['kind'])
   zeros.append(dict(history=h,occ=sorted(occ),kind=v['kind'],move=v['played']));continue
  r,dd=s.early(h,lambda x:(x['k']<4,x['incumbent']));prefix_nn+=r['actual_nn']
  ss={str(x['k']):x for x in r['prefix87']['trace']};assert set(ss)=={'0','1','2','4'}
  z=data_root(s,ev,h,ss,seed,j,color,occ,ctx,source)
  for tag,v in occ.items():
   if tag in ('G','T'):
    c=z['choices']['GEOM' if tag=='G' else 'FULL_G']
    assert (v['played'],v['actual_nn'],v['cap'])==(c['a'],c['nn'],c['k']),(source,j['id'],h,tag)
   else:
    c=z['readouts']['1'];assert (v['played'],v['actual_nn'],v['cap'])==(c['a'],c['nn'],1)
  z['prefix']=r;roots.append(z)
 ct=dict(episodes=1,roots=len(roots),zeros=len(zeros),stages=4*len(roots),new_games=new_games+sum(r['new_games'] for r in roots),reused_games=0 if old is None else len(games),prefix_nn=prefix_nn,verify_nn=verify_nn,game_nn=game_nn,continuation_nn=sum(r['new_nn'] for r in roots),reused_nn=0,physical=ev.rows-e0)
 assert ct['physical']==prefix_nn+verify_nn+game_nn+ct['continuation_nn']
 ep=dict(job=j,seed=seed,color=color,source=source,games=games,roots=roots,zeros=zeros,counts=ct)
 ep['telescope']=check_identity(ep);return ep
def retained_episode(s,ev,e,source,ref,ctx):
 e0=ev.rows;j=e['job'];seed=e['seed'];color=e['color'];roots=[]
 for i,old in enumerate(e['roots']):
  r=data_root(s,ev,old['history'],old['stages'],seed,j,color,old['occ'],ctx,source,old)
  r['old_ref']=dict(ref,root=i);roots.append(r)
 ct=dict(episodes=1,roots=len(roots),zeros=len(e['zeros']),stages=4*len(roots),new_games=sum(r['new_games'] for r in roots),reused_games=2+2*sum(len(r['reused']) for r in roots),prefix_nn=0,verify_nn=0,game_nn=0,continuation_nn=sum(r['new_nn'] for r in roots),reused_nn=sum(r['reused_nn'] for r in roots),physical=ev.rows-e0)
 assert ct['physical']==ct['continuation_nn']
 ep=dict(job=j,seed=seed,color=color,source=source,games=dict(G=e['base_game'],T=e['teacher_game']),roots=roots,zeros=e['zeros'],counts=ct,old_ref=ref)
 ep['telescope']=check_identity(ep);return ep
def worker(args):
 sp,seed,i,js=args;ctx=setup();ev=load_eval(seed);f=T/f'{sp}_{seed}_{i}.jsonl.gz';assert not f.exists();ct=C.Counter()
 with TeacherResident(ev,bin=T/'mcts_frozen91') as s,gzip.open(f,'wt',compresslevel=3) as out:
  def emit(e):
   ct.update(e['counts']);out.write(json.dumps(e,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');out.flush()
  if sp=='RETAINED':
   for split in ('HIST','TRAIN','TEST'):
    l=read(P91/f'{split}_LOCK.json')
    for a in l['files']:
     if a['seed']!=seed or a['shard']!=i:continue
     p=P91/a['file'];assert sha(p)==a['sha256']
     for no,e in enumerate(map(json.loads,gzip.open(p,'rt'))):
      emit(retained_episode(s,ev,e,'OLD91_'+split,dict(file=str(p.relative_to(ROOT)),sha256=a['sha256'],line=no),ctx))
  elif sp=='HIST':
   lock=read(P91/'ARENA_LOCK.json');wanted={j['id']:j for j in js};seen=set()
   for a in lock['files']:
    if a['seed']!=seed:continue
    p=P91/a['file'];assert sha(p)==a['sha256']
    for e in map(json.loads,gzip.open(p,'rt')):
     q=e['COMPACT_GEOM'];jid=q['job']['id'];color=q['color']
     if jid not in wanted:continue
     assert (jid,color) not in seen;seen.add((jid,color));emit(new_episode(s,ev,wanted[jid],seed,color,ctx,sp,e))
   assert len(seen)==len(js)*2
  else:
   for j in js:
    for color in j['color_order']:emit(new_episode(s,ev,j,seed,color,ctx,sp))
  assert ev.rows==s.checked==ct['physical'];ct['feature_rows']=s.checked;ct['leaf_rows']=s.deep
 print(sp,seed,i,dict(ct),flush=True);return dict(file=f.name,seed=seed,shard=i,sha256=sha(f),counts=dict(ct))
def run(sp):
 p=read(D/'PLAN92.json')
 if sp=='SMOKE':js=[dict(id=99999,opening=[0,8,25,40],family=[0,8,25,40],geometry='whole',split=sp,color_order=[1,-1])];fs=[worker((sp,101,0,js))]
 else:
  js=p['hist_jobs'] if sp=='HIST' else [j for j in p['jobs'] if j['split']==sp]
  assert sp in ('RETAINED','HIST','TRAIN','TEST')
  with ProcessPoolExecutor(max_workers=p['workers'],mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,[(sp,s,i,js[i::2]) for s in p['seeds'] for i in range(2)]))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['episodes']==(624 if sp=='RETAINED' else len(js)*2*(1 if sp=='SMOKE' else len(p['seeds'])))
 z=dict(files=fs,counts=dict(ct),plan=sha(D/'PLAN92.json'),binary=sha(T/'mcts_frozen91'),runner=sha(D/'collect92.py'),common=sha(D/'common92.py'))
 (T/f'{sp}_LOCK.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
 print(sp,'TOTAL',dict(ct),flush=True)
if __name__=='__main__':run(sys.argv[1])
