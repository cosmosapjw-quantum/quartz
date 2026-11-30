"""Recompute board outcomes, cost receipts, frozen decisions and family inference."""
from paths94 import *
from common94 import setup
from collect94 import locked,actual_pair
from policy94 import readout
from policy92 import callback as cb92
from audit91 import game
import json,gzip,collections as C,subprocess
import numpy as np

def same(a,b):
 if isinstance(a,dict):return set(a)==set(b) and all(same(a[k],b[k]) for k in a)
 if isinstance(a,list):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
 if isinstance(a,float):return abs(a-b)<=1e-11
 return a==b

def dataset(sp,ctx):
 l=read(T/f'{sp}_LOCK.json');assert l['plan']==sha(D/'PLAN94.json') and l['binary']==sha(T/'mcts_frozen93')
 assert l['runner']==sha(D/'collect94.py') and l['common']==sha(D/'common94.py')
 count=C.Counter();di=C.defaultdict(C.Counter);expo=C.Counter();seen=set();aud=C.Counter()
 for e in locked(T,sp):
  j=e['job'];key=(j['id'],e['seed'],e['color']);assert key not in seen;seen.add(key)
  expected=['SX1','SX2','S04'] if sp=='HIST' else ['SX2','S04'];assert set(e['games'])==set(expected)
  union={};ec=C.Counter()
  for a,g in e['games'].items():
   game(g,j['opening'],aud)
   for r in g['rows']:
    if r['arm']!='Q':continue
    ec[a+'/own_roots']+=1
    if actual_pair(r) is None:continue
    ec[a+'/changed_stops']+=1;s,d=actual_pair(r);k=(tuple(r['history']),r['cap']);z=union.setdefault(k,dict(s=s,d=d,arms=[]));z['arms'].append(a)
  assert ec==C.Counter(e['exposure']);expo.update(ec)
  assert set(union)=={(tuple(r['history']),r['stage']) for r in e['pairs']}
  calc=C.Counter(episodes=1,game_nn=0 if sp=='HIST' else sum(g['nn'] for g in e['games'].values()),new_games=0 if sp=='HIST' else len(expected),reused_games=len(expected) if sp=='HIST' else 0)
  for r in e['pairs']:
   z=union[tuple(r['history']),r['stage']];a,b=r['current'],r['previous'];assert a!=b and z['s']==r['snapshot'] and z['d']==r['decision'] and sorted(z['arms'])==r['arms']
   assert set(r['cont'])=={str(a),str(b)}
   for x,cs in r['cont'].items():
    assert set(cs)=={'GEOM'};g=cs['GEOM'];assert g['forced']==int(x) and g['mode']=='GEOM' and g['color']==e['color'];game(g,r['history']+[int(x)],aud)
   x,y=r['cont'][str(a)]['GEOM'],r['cont'][str(b)]['GEOM'];d=y['payoff']-x['payoff'];n=y['own_nn']-x['own_nn'];assert [d,n]==r['delta']['GEOM']
   u=di[str(r['stage'])];u['pairs']+=1;u['better']+=int(d>0);u['worse']+=int(d<0);u['positive_net']+=int(100*d-n>0);u['negative_net']+=int(100*d-n<0);u['net100']+=100*d-n
   assert sum(q['GEOM']['nn'] for q in r['cont'].values())==r['counts'].get('continuation_nn',0)+r['counts'].get('reused_nn',0)
   calc.update(r['counts'])
  calc['pairs']=len(e['pairs']);calc['physical']=calc['game_nn']+calc['continuation_nn'];assert calc==C.Counter(e['counts']);count.update(calc)
 assert count==C.Counter(l['counts'])
 if sp=='TRAIN':assert seen=={(j['id'],s,c) for j in ctx['plan']['jobs'] if j['split']==sp for s in ctx['plan']['seeds'] for c in (1,-1)}
 else:assert len(seen)==288
 return dict(counts=dict(count),contrasts={k:dict(v) for k,v in di.items()},exposure=dict(expo),receipt_checks=dict(aud))

def vec(g):
 q=[r for r in g['rows'] if r['arm']=='Q']
 return np.array([1,g['score2']/2,g['own_nn'],len(q),sum(r['cpu_ns'] for r in q)/1e6,sum(r['wall_ns'] for r in q)/1e6])

def stat(a):
 n,y,nn,m,c,w=map(float,a)
 return dict(games=int(n),score=y/n,own_nn=int(nn),own_moves=int(m),nn_game=nn/n,nn_move=nn/m,cpu_ms_game=c/n,wall_ms_game=w/n)

def effect(a,b):
 return np.stack([a[...,1]/a[...,0]-b[...,1]/b[...,0],1-(a[...,2]/a[...,3])/(b[...,2]/b[...,3]),1-(a[...,4]/a[...,0])/(b[...,4]/b[...,0]),2*(a[...,1]/a[...,0]-b[...,1]/b[...,0])-.01*(a[...,2]/a[...,0]-b[...,2]/b[...,0])],axis=-1)

def arena(sp,ctx,m):
 l=read(T/f'{sp}_LOCK.json');p=ctx['plan'];names=m['arms']
 for key,f in [('plan','PLAN94.json'),('runner','arena94.py'),('common','common94.py'),('policy','policy94.py'),('candidates','CANDIDATES94.json')]:assert l[key]==sha(D/f),key
 assert l['binary']==sha(T/'mcts_frozen93') and l['arms']==names
 assert l['model']==(sha(D/'MODEL94.json') if sp=='ARENA' else None)
 ct=C.Counter();seen=set();fam=C.defaultdict(lambda:C.defaultdict(lambda:np.zeros(6)));ret=C.defaultdict(C.Counter)
 for ep in locked(T,sp):
  a=ep['COMPACT_GEOM'];j=a['job'];key=(j['id'],a['seed'],a['color']);assert key not in seen and j in p['jobs'] and j['split']==sp;seen.add(key);assert set(ep)==set(names)
  for name,g in ep.items():
   game(g,j['opening'],ct);fam[j['id']][name]+=vec(g)
   for r in g['rows']:
    if r['arm']!='Q' or name not in m['candidates']:continue
    state=dict(active=False,prev=None);trace=r.get('prefix87',{}).get('trace',[]);assert len(trace)==len(r['frg94'])
    for s,z in zip(trace,r['frg94']):
     go,a,z1=cb92(ctx['old93']['old']['candidates']['SX2'],s,g['seed'],ctx,state)
     a1,rr=readout(name,m['candidates'][name],s,g['seed'],z1,go,a)
     assert same(z,dict(z1,frg94=rr,played=a1))
     if rr:ret[name]['eligible']+=1;ret[name]['kept']+=int(a1==rr['previous']);ret[name]['changed_from_SX2']+=int(a1!=a)
    if r['frg94']:assert r['played']==r['frg94'][-1]['played']
  ct['episodes']+=1
 assert seen=={(j['id'],s,c) for j in p['jobs'] if j['split']==sp for s in p['seeds'] for c in (1,-1)}
 for k,ck in [('episodes','episodes'),('games','games'),('moves','move_receipts'),('physical','move_physical')]:assert l['counts'][k]==ct[ck],(k,l['counts'][k],ct[ck])
 fs=sorted(fam);A=np.array([[fam[f][a] for a in names] for f in fs]);tot=A.sum(0);rng=np.random.default_rng(p['bootstrap_seed']);idx=rng.integers(len(fs),size=(p['bootstrap_reps'],len(fs)));boot=A[idx].sum(1)
 pairs=[(a,'COMPACT_GEOM') for a in names if a!='COMPACT_GEOM']+[(a,'SX2') for a in m['candidates']]+[('COMPACT_GEOM','KX5'),('NORETAIN','SX2'),('R05','SX2'),('F01','F02'),('F03','F00'),('F06','F05')]
 ci={}
 for a,b in pairs:
  i,j=names.index(a),names.index(b);lo,hi=np.quantile(effect(boot[:,i],boot[:,j]),[.025,.975],axis=0)
  ci[a+'_vs_'+b]=dict(point=effect(tot[i],tot[j]).tolist(),lo=lo.tolist(),hi=hi.tolist())
 return dict(counts=dict(ct),stats={a:stat(tot[i]) for i,a in enumerate(names)},comparisons=ci,fields=['score_difference','NN_per_move_saving','CPU_per_game_saving','signed_priced_net_difference'],retention={k:dict(v) for k,v in ret.items()},interval_scope='paired family percentile bootstrap, marginal exploratory 95% intervals; all checkpoints/colors kept inside family, no simultaneous/P2 guarantee')

def main():
 ctx=setup();m=read(D/'CANDIDATES94.json');p=ctx['plan'];prior=set()
 for f,h in p['prior_locks'].items():
  assert sha(ROOT/f)==h
  for j in read(ROOT/f).get('jobs',[]):
   v=j.get('opening') if isinstance(j,dict) else None
   if isinstance(v,list) and len(v)==4 and all(type(a)==int and 0<=a<49 for a in v):prior.add(family(v))
 fresh=[family(j['opening']) for j in p['jobs']];assert len(fresh)==len(set(fresh))==76 and not set(fresh)&prior and len(prior)==p['prior_families']
 for stage,file in [('C06','CANDIDATES94.json'),('C07F','MODEL94.json')]:
  rec=next(r for r in map(json.loads,(Path.home()/'Dropbox/personal_projects/quartz_origin94_frg_backups/STAGE_RECEIPTS.jsonl').read_text().splitlines()) if r['stage']==stage)
  assert subprocess.check_output(['git','-C',str(ROOT),'show',rec['head']+':'+str((D/file).relative_to(ROOT))])==(D/file).read_bytes()
 z=dict(overlap=dict(prior=len(prior),fresh=len(fresh),overlap=0),datasets={},arenas={})
 for sp in ('HIST','TRAIN'):z['datasets'][sp]=dataset(sp,ctx);print('DATA94',sp,z['datasets'][sp]['counts'],flush=True)
 for sp in ('CAL','ARENA'):z['arenas'][sp]=arena(sp,ctx,m);print('ARENA94',sp,z['arenas'][sp]['counts'],z['arenas'][sp]['retention'],flush=True)
 z['sources']={f:sha(D/f) for f in ['PLAN94.json','CANDIDATES94.json','MODEL94.json','fit94.py','policy94.py','collect94.py','common94.py','arena94.py','select94.py','audit94.py']}
 (D/'AUDIT94.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n');print('AUDIT94 pass_scoped',flush=True)
if __name__=='__main__':main()
