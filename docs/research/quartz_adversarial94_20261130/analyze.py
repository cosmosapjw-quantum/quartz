"""Read-only full-trajectory audit and family-level benchmark inference."""
from benchmark import *
import numpy as np
from collections import defaultdict,Counter
from statistics import median

def win_at(board,a,p,n,k):
 r,c=divmod(a,n)
 for dr,dc in ((0,1),(1,0),(1,1),(1,-1)):
  count=1
  for s in (-1,1):
   rr,cc=r+s*dr,c+s*dc
   while 0<=rr<n and 0<=cc<n and board[rr*n+cc]==p:
    count+=1;rr+=s*dr;cc+=s*dc
  if count>=k:return True
 return False
def replay(h,n,k):
 b=[0]*(n*n);w=None
 for i,a in enumerate(h):
  assert w is None and type(a)==int and 0<=a<n*n and b[a]==0
  p=1-2*(i%2);b[a]=p
  if win_at(b,a,p,n,k):w=p
  elif i+1==n*n:w=0
 return b,w
def direct_threats(h,n,k):
 b,w=replay(h,n,k);assert w is None;p=1-2*(len(h)%2)
 legal=[a for a,v in enumerate(b) if not v]
 wins=lambda sign,ls:[a for a in ls if win_at(b,a,sign,n,k)]
 ow,op=wins(p,legal),wins(-p,legal)
 forks=[]
 if not ow and not op:
  for sign in (p,-p):
   fs=[]
   for a in legal:
    b[a]=sign
    if sum(win_at(b,x,sign,n,k) for x in legal if x!=a)>=2:fs.append(a)
    b[a]=0
   forks.append(fs)
 else:forks=[[],[]]
 return dict(own_win=ow,opp_win=op,own_fork=forks[0],opp_fork=forks[1])
def auditrow(r,h,lane,j):
 a=r['receipt'];assert a['history']==h and r['move'] not in h and r['move']==a['move' if lane=='NN' else 'best']
 assert r['nn']==a['physical_nn' if lane=='NN' else 'NN_calls'] and r['visits']==a['visits'] and min(r['nn'],r['cpu_ns'],r['wall_ns'])>=0
 if lane=='NN':
  cr=a['cache_receipt'];keys=[(x,y,p,tuple(z)) for x,y,p,z in cr['keys']]
  assert len(set(keys))==cr['physical']==r['nn']==a['actual_nn'] and len(keys)==cr['logical']
  assert a['lock']==(r.get('policy')!='B32') if 'policy' in r else True
  assert 0<=r['nn']<=33 and (r['nn']<=5 if r.get('policy')=='COMPACT_GEOM' else True)
 else:
  assert a['seed']==rf.e.seed(j,len(h)) and a['player']==1-2*(len(h)%2) and a['threads']==1
  if 'policy' in r:assert a['locked']==r['policy'].startswith('Q')
  assert r['nn']<=a['cap'] and r['visits']<=a['cap']
def auditgame(g,h,lane,j,n,k):
 b,w=replay(h,n,k);h=h.copy();nn=0
 for r in g['rows']:
  assert w is None and r['ply']==len(h) and r['player']==1-2*(len(h)%2)
  assert r['policy']==(g['q'] if r['player']==g['color'] else g['b'])
  auditrow(r,h,lane,j);a=r['move'];b[a]=r['player'];h.append(a);nn+=r['nn']
  if win_at(b,a,r['player'],n,k):w=r['player']
  elif len(h)==n*n:w=0
 assert h==g['history'] and w is not None and w==g['winner'] and nn==g['nn']
def records(lock):
 out=[]
 for x in lock['files']:
  p=T/x['file'];assert sha(p)==x['sha256']
  with gzip.open(p,'rt') as f:out.extend(map(json.loads,f))
 return out
def seat(g,c):
 rr=[r for r in g['rows'] if r['player']==c]
 return dict(score=(1+c*g['winner'])/2,nn=sum(r['nn'] for r in rr),moves=len(rr),cpu=sum(r['cpu_ns'] for r in rr)/1e6,wall=sum(r['wall_ns'] for r in rr)/1e6,zero=sum(r['nn']==0 for r in rr),paid=sum(r['nn']>0 for r in rr),proof_ms=sum(r['receipt'].get('proof_ns',1000*r['receipt'].get('proof_us',0)) for r in rr)/1e6)
def root_quality(z,r):
 a=r['move'];w=z['own_win'];op=z['opp_win'];f=z['own_fork']
 return dict(win_eligible=bool(w),win_hit=bool(w) and a in w,block_eligible=not w and len(op)==1,block_hit=not w and len(op)==1 and a==op[0],fork_eligible=not w and not op and bool(f),fork_hit=not w and not op and a in f,leaves_immediate_loss=not (a in w) and any(x!=a for x in op))
def aggregate(v,price):
 # [game count, scores, calls, moves, CPU ms, proof-zero roots, baseline calls, baseline moves, baseline CPU, baseline zero]
 sums=np.sum(v,axis=0);g,s,c,m,t,z,bc,bm,bt,bz=sums
 ratio=lambda a,b:float(a/b) if b else None
 qm=ratio(c,m);bbm=ratio(bc,bm)
 return dict(games=int(g),score=ratio(s,g),calls=int(c),moves=int(m),nn_move=qm,baseline_nn_move=bbm,nn_game=ratio(c,g),baseline_nn_game=ratio(bc,g),saving_move=1-qm/bbm if bbm and qm is not None else None,saving_game=1-c/bc if bc else None,cpu_ms_move=ratio(t,m),baseline_cpu_ms_move=ratio(bt,bm),cpu_ms_game=ratio(t,g),baseline_cpu_ms_game=ratio(bt,g),cpu_saving_move=1-(t/m)/(bt/bm) if m and bt and bm else None,zero_fraction=ratio(z,m),baseline_zero_fraction=ratio(bz,bm),signed_net_per_game=float(2*(s/g-.5)-price*(c-bc)/g))
def vec(q,b):
 return [1,q['score'],q['nn'],q['moves'],q['cpu'],q['zero'],b['nn'],b['moves'],b['cpu'],b['zero']]
def boot(byfam,price,seed):
 # Resample opening families within each stratum; checkpoints and colors stay together.
 rng=np.random.default_rng(seed);groups=[np.array(list(v.values())) for v in byfam.values()]
 a=np.zeros((4000,10))
 for g in groups:a+=g[rng.integers(len(g),size=(4000,len(g)))].sum(1)
 g,s,c,m,t,z,bc,bm,bt,bz=a.T
 def ci(x):
  x=x[np.isfinite(x)];return [float(v) for v in np.quantile(x,[.025,.975])] if len(x)==4000 else None
 with np.errstate(divide='ignore',invalid='ignore'):
  return dict(score=ci(s/g),saving_move=ci(1-(c/m)/(bc/bm)),signed_net_per_game=ci(2*(s/g-.5)-price*(c-bc)/g))
def main():
 p=validate_plan();results={};examples=[];totals=C.Counter()
 for lane,n,k,b,qs,price in [('NN',7,4,'B32',['COMPACT_GEOM'],.01),('RAPFI',15,5,'B128',['Q64','Q96'],.002)]:
  lock=read(T/f'{lane}_LOCK.json');assert lock['plan']==sha(D/'PLAN.json') and lock['source']==sha(D/'benchmark.py')
  cf_lock=read(T/f'CF_{lane}_LOCK.json');assert cf_lock['base_lock']==sha(T/f'{lane}_LOCK.json') and cf_lock['source']==sha(D/'root_counterfactual.py')
  eps=records(lock);cfs={(x['job']['id'],x['seed']):x for x in records(cf_lock)}
  expected={(j['id'],s) for j in p['jobs'][lane] for s in (p['seeds'] if lane=='NN' else [0])}
  assert len(eps)==len(cfs)==len(expected) and {(x['job']['id'],x['seed']) for x in eps}==set(cfs)==expected
  truth={}
  for j in p['jobs'][lane]:
   z=direct_threats(j['opening'],n,k);assert z==j['root_features'],(lane,j,z)
   truth[j['id']]=z
  fs=defaultdict(lambda:defaultdict(dict));seeds=defaultdict(list);roles=defaultdict(list);rootstats=defaultdict(C.Counter);cats=defaultdict(C.Counter);cfstats=defaultdict(C.Counter);div=defaultdict(C.Counter);tally=C.Counter();cft=C.Counter();samecap=C.Counter()
  for ep in eps:
   j=ep['job'];assert j==p['jobs'][lane][j['id']];h=j['opening'];st=j['stratum'];s=ep['seed'];side=1-2*(len(h)%2);z=truth[j['id']];base=ep['games'][b+':'+str(side)];br=base['rows'][0];cf=cfs[(j['id'],s)];assert cf['job']==j and cf['base_move']==br['move']
   for g in ep['games'].values():auditgame(g,h,lane,j,n,k);tally.update(games=1,rows=len(g['rows']),calls=g['nn'])
   assert set(ep['games'])=={b+':'+str(side)}|{q+':'+str(c) for q in qs for c in (side,-side)}
   if lane=='RAPFI':
    r=ep['extra']['B96'];auditrow(r,h,lane,j);tally.update(diagnostic_roots=1,calls=r['nn'])
    qr=ep['games']['Q96:'+str(side)]['rows'][0]
    samecap.update(n=1,q96_calls=qr['nn'],b96_calls=r['nn'],q96_cpu=qr['cpu_ns'],b96_cpu=r['cpu_ns'],disagree=int(qr['move']!=r['move']),both_paid=int(qr['nn']>0 and r['nn']>0),b96_b128_disagree=int(r['move']!=br['move']))
   for a,g in cf['alts'].items():
    assert int(a)!=br['move'] and int(a) in cf['refs'].values()
    auditgame(g,h+[int(a)],lane,j,n,k);cft.update(continuations=1,calls=g['nn'],rows=len(g['rows']))
   assert set(map(int,cf['alts']))==set(cf['refs'].values())-{br['move']}
   for q in qs:
    for c in (side,-side):
     g=ep['games'][q+':'+str(c)];a,base_seat=seat(g,c),seat(base,c)
     v=np.array(vec(a,base_seat));f=fs[q][st];f[j['id']]=f.get(j['id'],np.zeros(10))+v;seeds[q,s].append(v);roles[q,st,'first' if c==side else 'reply'].append(v)
     for r in g['rows']:
      if r['player']==c:
       cats[q,st].update({r['kind']:1,'all':1,'paid':int(r['nn']>0),'calls':r['nn'],'proof_ms':r['receipt'].get('proof_ns',1000*r['receipt'].get('proof_us',0))/1e6})
     # First divergence from baseline mirror; the non-Quartz player has identical action under identical history.
     idx=next((i for i,(x,y) in enumerate(zip(g['rows'],base['rows'])) if x['move']!=y['move']),None)
     if idx is None:
      assert g['history']==base['history']
     else:
      x,y=g['rows'][idx],base['rows'][idx];assert x['player']==c and x['receipt']['history']==y['receipt']['history']
      d=a['score']-base_seat['score'];div[q,st].update(n=1,worse=int(d<0),better=int(d>0),same=int(d==0),at_initial=int(idx==0),zero_visit=int(x['visits']==0 and x['nn']>0),proof=int(x['nn']==0))
      if d<0:
       examples.append(dict(lane=lane,q=q,stratum=st,id=j['id'],seed=s,color=c,kind='whole_policy_loss',delta=d,ply=x['ply'],history=x['receipt']['history'],q_move=x['move'],b_move=y['move'],q_nn=x['nn'],b_nn=y['nn'],q_visits=x['visits'],q_kind=x['kind'],q_proof=x['proof'],q_winner=g['winner'],b_winner=base['winner'],root_first=idx==0))
   for q in [*qs,*(['B96'] if lane=='RAPFI' else [])]:
    qr=ep['extra'][q] if q=='B96' else ep['games'][q+':'+str(side)]['rows'][0]
    assert cf['refs'][q]==qr['move'];g=cf['alts'].get(str(qr['move']),base);sg=(1+side*g['winner'])/2;sb=(1+side*base['winner'])/2
    ds=sg-sb;rs=rootstats[q,st]
    rs.update(n=1,disagree=int(qr['move']!=br['move']),q_calls=qr['nn'],b_calls=br['nn'],q_cpu_ns=qr['cpu_ns'],b_cpu_ns=br['cpu_ns'],q_zero=int(qr['nn']==0),b_zero=int(br['nn']==0),q_paid_zero_visit=int(qr['nn']>0 and qr['visits']==0),both_zero=int(qr['nn']==0 and br['nn']==0))
    for label,r in [('q',qr),('b',br)]:
     rs.update({label+'_'+a:int(v) for a,v in root_quality(z,r).items()})
    cc=cfstats[q,st];cc.update(n=1,disagree=int(qr['move']!=br['move']),better=int(ds>0),worse=int(ds<0),equal=int(ds==0),delta=ds)
    if ds<0:
     examples.append(dict(lane=lane,q=q,stratum=st,id=j['id'],seed=s,color=side,kind='root_only_loss',delta=ds,history=h,q_move=qr['move'],b_move=br['move'],q_nn=qr['nn'],b_nn=br['nn'],q_visits=qr['visits'],q_kind=qr['kind'],q_proof=qr['proof'],q_winner=g['winner'],b_winner=base['winner']))
  assert dict(tally)=={a:b for a,b in lock['counts'].items() if a!='episodes'},(tally,lock['counts'])
  assert dict(cft)=={a:b for a,b in cf_lock['counts'].items() if a!='episodes'},(cft,cf_lock['counts'])
  totals.update(tally);totals.update(cf_calls=cft['calls'],cf_continuations=cft['continuations'],cf_rows=cft['rows'])
  laneout=dict(counts=dict(tally),counterfactual_counts=dict(cft),root_same_cap=dict(samecap),policies={})
  for q in qs:
   f=fs[q];allv=[v for group in f.values() for v in group.values()]
   qout=dict(overall=aggregate(allv,price),ci=boot(f,price,949900),strata={},checkpoint={str(s):aggregate(v,price) for (a,s),v in seeds.items() if a==q})
   for st in STRATA:
    row=aggregate(list(f[st].values()),price)
    row.update(ci=boot({st:f[st]},price,949900),first=aggregate(roles[q,st,'first'],price),reply=aggregate(roles[q,st,'reply'],price),root=dict(rootstats[q,st]),root_counterfactual=dict(cfstats[q,st]),first_divergence=dict(div[q,st]),routes=dict(cats[q,st]))
    qout['strata'][st]=row
   laneout['policies'][q]=qout
  if lane=='RAPFI':laneout['B96_root']={st:dict(root=rootstats['B96',st],counterfactual=cfstats['B96',st]) for st in STRATA}
  results[lane]=laneout
 dump(D/'RESULTS.json',dict(results=results,totals=dict(totals),examples=examples,scope='stratified challenge set, not natural occupancy; bootstrap marginal family intervals; CPU is shared-host measured execution; B/B matched cost denominator; first root forced and fixed baseline continuation is policy-relative, not minimax'))
 print('AUDIT',dict(totals),flush=True)
 for lane,o in results.items():
  for q,a in o['policies'].items():
   print(lane,q,'OVERALL',a['overall'],'CI',a['ci'])
   for st,x in a['strata'].items():
    print(st, 'score',round(x['score'],4),'calls/move',x['nn_move'],x['baseline_nn_move'],'save',x['saving_move'],'CPU',x['cpu_ms_move'],x['baseline_cpu_ms_move'],'root', {k:v for k,v in x['root'].items() if k in ('n','disagree','q_calls','b_calls','q_zero','b_zero','q_paid_zero_visit','q_win_hit','b_win_hit','q_block_hit','b_block_hit','q_fork_hit','b_fork_hit')},'cf',x['root_counterfactual'],'firstdiv',x['first_divergence'])
  if lane=='RAPFI':print('SAME_CAP',o['root_same_cap'])
if __name__=='__main__':main()
