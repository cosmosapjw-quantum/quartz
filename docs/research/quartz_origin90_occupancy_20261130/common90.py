"""Frozen same-evaluator policies and completed terminal continuations."""
from paths90 import D,T,ROOT,P89,P87,read,sha
from collect89 import inputs,load_eval,outcome,qsearch,b
from selector89 import base,callback as oldcallback,geom
from early87 import STAGES,frozen_move,choose as choose87
import time

def frozen_inputs():
 p=read(D/'PLAN90.json');old=read(P89/'MODEL89.json')
 for path,h in p['refs'].items():assert sha(ROOT/path)==h
 for m in p['models'].values():assert sha(m['path'])==m['sha256']
 doc,ref,joint=inputs();arms=dict(read(P89/'PLAN89.json')['arms'])
 ga=read(D/'GA90.json')
 for x in ga['children']:arms[x['id']]=dict(genes=x['genes'],adaptive=True,mode='ORIGINAL',target=8)
 return dict(plan=p,old=old,doc=doc,ref=ref,joint=joint,arms=arms,children=[x['id'] for x in ga['children']])

def search(s,h,name,seed,ctx,model=None):
 doc,ref,joint=ctx['doc'],ctx['ref'],ctx['joint'];cb=lambda snap:base(snap,seed,doc,ref,b)
 t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(s.clock)
 if name=='B32':r=s.search(h,False);mv=r['move']
 elif name in ('GEOM','NATIVE_GEOM','COMPACT_GEOM'):
  if name=='GEOM':r,dd=s.early(h,cb)
  else:r=(s.compact_geom if name=='COMPACT_GEOM' else s.native_geom)(h,seed,cb)
  mv=r['move']
 elif name=='KX5':
  r,dd=s.early(h,lambda snap:(snap['k']<4,frozen_move(snap,seed,doc,ref,b,'KX5') if snap['k']==4 else snap['incumbent']));mv=r['move']
 elif name=='FULL_G' or model and (name in model['grammars'] or name in model.get('aliases',{})):
  if name=='FULL_G':g=ctx['old']['grammars'][ctx['old']['aliases']['FULL_G']];fn=oldcallback
  else:
   a=model.get('aliases',{}).get(name,name)
   if a=='GEOM':return search(s,h,'GEOM',seed,ctx)
   g=model['grammars'][a]
   from policy90 import callback as fn
  st={};records=[]
  def choose(snap):
   go,a,z,tr=fn(snap,seed,g['spec'],g['model'],doc,ref,b,st)
   records.append(dict(k=snap['k'],move=int(a),go=bool(go),posterior=z,trigger=bool(tr)))
   return go,a
  r,dd=s.early(h,choose);mv=r['move'];r['rescue90']=dict(decisions=records,rescued=bool(st.get('rescue')))
 else:
  r,cc,mv=qsearch(s,h,ctx['arms'],name,doc,ref,joint)
  r['native_choice90']=cc
 assert mv not in h and 0<=mv<49 and r['history']==h
 r['played']=int(mv)
 r['cpu_ns']=time.process_time_ns()-c+time.clock_gettime_ns(s.clock)-clk
 r['wall_ns']=time.perf_counter_ns()-t
 return r

def play(s,ev,h,color,name,seed,ctx,model=None,slim=False):
 h=h.copy();rows=[];e0=ev.rows
 while outcome(h) is None:
  side=1-2*(len(h)%2);own=side==color
  r=search(s,h,name if own else 'B32',seed,ctx,model)
  r.update(arm='Q' if own else 'B',player=side,ply=len(h))
  if slim:
   r={k:r[k] for k in ('history','played','arm','player','ply','kind','cap','actual_nn','cpu_ns','wall_ns','wire_bytes','cache_receipt')}
  rows.append(r);h.append(r['played'])
 w=outcome(h);nn=sum(r['actual_nn'] for r in rows)
 assert ev.rows-e0==nn
 return dict(policy=name,color=color,seed=seed,history=h,rows=rows,winner=w,payoff=color*w,
  score2=1+color*w,nn=nn,own_nn=sum(r['actual_nn'] for r in rows if r['arm']=='Q'))

def continuation(s,ev,h,a,mode,seed,ctx):
 actor=1-2*(len(h)%2)
 z=play(s,ev,h+[a],actor,mode,seed,ctx,slim=True)
 z.update(forced=a,actor=actor,mode=mode)
 return z

def old_choice(stages,seed,ctx):
 g=ctx['old']['grammars'][ctx['old']['aliases']['FULL_G']];state={}
 for k in STAGES:
  go,a,z,tr=oldcallback(stages[str(k)],seed,g['spec'],g['model'],ctx['doc'],ctx['ref'],b,state)
  if not go:return dict(k=k,a=int(a),nn=stages[str(k)]['physical'],rescued=bool(state.get('rescue')))
 raise AssertionError('no FULL_G stop')

def root_choices(stages,seed,ctx):
 model,spec=geom();r=dict(stages=stages,seed=seed)
 k,a=choose87(model,r,spec,ctx['doc'],ctx['ref'],b)
 k1,a1=choose87(model,r,spec,ctx['doc'],ctx['ref'],b,STAGES[STAGES.index(k)+1]) if k<4 else (k,a)
 a4=frozen_move(stages['4'],seed,ctx['doc'],ctx['ref'],b,'KX5')
 z={name:dict(k=j,a=int(m),nn=stages[str(j)]['physical']) for name,j,m in [('GEOM',k,a),('NEXT',k1,a1),('FULL',4,a4)]}
 z['FULL_G']=old_choice(stages,seed,ctx)
 return z
