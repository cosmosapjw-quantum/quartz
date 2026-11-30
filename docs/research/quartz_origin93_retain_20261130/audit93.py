"""Independent coordinate terminal and physical receipts, readout-only intervention and registry amortization."""
from paths93 import *
from runtime93 import setup
from collect93 import locked,actual_pair
from policy93 import features,readout
from policy92 import callback as cb92
from arena93 import parity
from audit91 import game
import json,gzip,collections as C,subprocess,math
import numpy as np
def checked(sp):
 l=read(D/f'{sp}_LOCK.json');assert l['plan']==sha(D/'PLAN93.json')
 assert l['binary']==sha(T/('mcts_native93' if sp in ('CAL','ARENA') else 'mcts_frozen92'))
 for k,f in [('runner','arena93.py' if sp in ('CAL','ARENA') else 'collect93.py'),('common','runtime93.py' if sp in ('CAL','ARENA') else 'common93.py')]:assert l[k]==sha(D/f)
 if sp in ('CAL','ARENA'):
  assert l['policy']==sha(D/'policy93.py') and l['bridge']==sha(D/'bridge93.py') and l['candidates']==sha(D/'CANDIDATES93.json') and l['model']==(sha(D/'MODEL93.json') if sp=='ARENA' else None)
 return l
def dataset(sp,ctx):
 l=checked(sp);ct=C.Counter();di=C.defaultdict(C.Counter);p=ctx['plan'];seen=set();pairs=0
 for e in locked(D,sp):
  j=e['job'];seed=e['seed'];color=e['color'];key=(j['id'],seed,color);assert key not in seen;seen.add(key)
  expected=['SX1','SX2','S04'] if sp=='HIST' else ['SX2','S04'];assert set(e['games'])==set(expected)
  union={}
  for a,g in e['games'].items():
   game(g,j['opening'],ct)
   for r in g['rows']:
    if r['arm']!='Q' or actual_pair(r) is None:continue
    s,d=actual_pair(r);k=(tuple(r['history']),r['cap']);z=union.setdefault(k,dict(s=s,d=d,arms=[]));z['arms'].append(a)
  assert set(union)=={(tuple(r['history']),r['stage']) for r in e['pairs']}
  calc=C.Counter(episodes=1,game_nn=0 if sp=='HIST' else sum(g['nn'] for g in e['games'].values()),new_games=0 if sp=='HIST' else len(expected),reused_games=len(expected) if sp=='HIST' else 0)
  for r in e['pairs']:
   z=union[tuple(r['history']),r['stage']];a,b=r['current'],r['previous'];assert a!=b and z['s']==r['snapshot'] and z['d']==r['decision'] and sorted(z['arms'])==r['arms']
   assert set(r['cont'])=={str(a),str(b)}
   for x,cs in r['cont'].items():
    for mode,g in cs.items():assert g['forced']==int(x) and g['mode']==mode and g['color']==color;game(g,r['history']+[int(x)],ct)
   for mode in ('GEOM','FULL_G'):
    x,y=r['cont'][str(a)][mode],r['cont'][str(b)][mode];d=y['payoff']-x['payoff'];n=y['own_nn']-x['own_nn'];assert [d,n]==r['delta'][mode]
    u=di[f'{r["stage"]}/{mode}'];u['pairs']+=1;u['better_payoff']+=int(d>0);u['worse_payoff']+=int(d<0);u['positive']+=int(100*d-n>0);u['negative']+=int(100*d-n<0);u['net100']+=100*d-n
   assert sum(x['nn'] for cs in r['cont'].values() for x in cs.values())==r['counts'].get('continuation_nn',0)+r['counts'].get('reused_nn',0)
   calc.update(r['counts']);pairs+=1
  calc['pairs']=len(e['pairs']);calc['physical']=calc['game_nn']+calc['continuation_nn'];assert calc==C.Counter(e['counts'])
  ct.update({k:v for k,v in calc.items() if k!='games'})
 assert len(seen)==l['counts']['episodes'] and pairs==l['counts']['pairs'] and all(ct[k]==l['counts'][k] for k in l['counts'])
 if sp!='HIST':assert seen=={(j['id'],s,c) for j in p['jobs'] if j['split']==sp for s in p['seeds'] for c in (1,-1)}
 return dict(counts=dict(ct),contrasts={k:dict(v) for k,v in di.items()})
def vec(g):
 q=[r for r in g['rows'] if r['arm']=='Q'];return np.array([1,g['score2']/2,g['own_nn'],len(q),sum(r['cpu_ns'] for r in q)/1e6,sum(r['wall_ns'] for r in q)/1e6,sum(r['request_bytes'] for r in q),sum(r['wire_bytes'] for r in q)])
def stat(a):
 n,y,nn,m,c,w,req,resp=map(float,a);return dict(games=int(n),score=y/n,own_nn=int(nn),own_moves=int(m),nn_game=nn/n,nn_move=nn/m,cpu_ms_game=c/n,wall_ms_game=w/n,request_game=req/n,response_game=resp/n,total_wire_game=(req+resp)/n)
def effect(a,b):
 return np.stack([a[...,1]/a[...,0]-b[...,1]/b[...,0],1-(a[...,2]/a[...,3])/(b[...,2]/b[...,3]),1-(a[...,4]/a[...,0])/(b[...,4]/b[...,0]),1-(a[...,6]/a[...,0])/(b[...,6]/b[...,0]),1-((a[...,6]+a[...,7])/a[...,0])/((b[...,6]+b[...,7])/b[...,0]),2*(a[...,1]/a[...,0]-b[...,1]/b[...,0])-.01*(a[...,2]/a[...,0]-b[...,2]/b[...,0])],axis=-1)
def arena(sp,ctx,m):
 l=checked(sp);names=l['arms'];p=ctx['plan'];ct=C.Counter();seen=set();fam=C.defaultdict(lambda:C.defaultdict(lambda:np.zeros(8)));ret=C.defaultdict(C.Counter);regs=C.defaultdict(C.Counter);regroots=C.Counter()
 for z in l['files']:
  f=D/z['file'];assert sha(f)==z['sha256'];assert [r['id'] for r in z['registration']]==[0,1]
  for name,r in zip(('REG_SX1','REG_SX2'),z['registration']):regs[name].update(r)
  for ep in map(json.loads,gzip.open(f,'rt')):
   parity(ep);a=ep['COMPACT_GEOM'];j=a['job'];key=(j['id'],a['seed'],a['color']);assert key not in seen and j in p['jobs'] and j['split']==sp;seen.add(key)
   for name,g in ep.items():
    game(g,j['opening'],ct);fam[j['id']][name]+=vec(g)
    for r in g['rows']:
     if r['arm']!='Q':continue
     if name.startswith('REG_'):regroots[name]+=1
     if name not in ('NORETAIN','ALWAYS') and name not in m['candidates']:continue
     st=dict(active=False,prev=None)
     for s,z0 in zip(r.get('prefix87',{}).get('trace',[]),r['retention93']):
      go,a,z1=cb92(m['old']['candidates']['SX2'],s,g['seed'],ctx,st);q,rr=readout(name,m['candidates'].get(name),s,g['seed'],z1,go,a)
      for k,v in z1.items():assert z0[k]==v or isinstance(v,float) and abs(z0[k]-v)<1e-12
      assert z0['played']==q and z0['retention93']==rr
      if rr:ret[name]['eligible']+=1;ret[name]['kept']+=int(q==rr['previous']);ret[name]['changed_from_acquisition']+=int(q!=a)
     if r['retention93']:assert r['played']==r['retention93'][-1]['played']
   ct['episodes']+=1
 assert seen=={(j['id'],s,c) for j in p['jobs'] if j['split']==sp for s in p['seeds'] for c in (1,-1)}
 assert ct['episodes']==l['counts']['episodes'] and ct['games']==l['counts']['games'] and ct['move_receipts']==l['counts']['moves'] and ct['move_physical']==l['counts']['physical']
 ids=sorted(fam);A=np.array([[fam[f][a] for a in names] for f in ids]);tot=A.sum(axis=0);rng=np.random.default_rng(p['bootstrap_seed']);idx=rng.integers(len(ids),size=(p['bootstrap_reps'],len(ids)));boot=A[idx].sum(axis=1)
 pairs=[(a,'COMPACT_GEOM') for a in names if a!='COMPACT_GEOM']+[(a,'SX2') for a in ('NORETAIN','ALWAYS',*m['candidates'])]+[('REG_SX1','DYN_SX1'),('REG_SX2','DYN_SX2'),('COMPACT_GEOM','KX5')]
 ci={}
 for a,b in pairs:
  i,j=names.index(a),names.index(b);lo,hi=np.quantile(effect(boot[:,i],boot[:,j]),[.025,.975],axis=0);ci[a+'_vs_'+b]=dict(point=effect(tot[i],tot[j]).tolist(),lo=lo.tolist(),hi=hi.tolist())
 stats={a:stat(tot[i]) for i,a in enumerate(names)};amort={}
 for a,r in regs.items():
  b=a.replace('REG_','DYN_');x,y=stats[a],stats[b];N=x['games'];regcpu=r['cpu_ns']/1e6/N;rb=(r['request_bytes']+r['wire_bytes'])/N
  amort[a]=dict(registration_cpu_ms_game=regcpu,registration_bytes_game=rb,cpu_saving_with_registration=1-(x['cpu_ms_game']+regcpu)/y['cpu_ms_game'],wire_saving_with_registration=1-(x['total_wire_game']+rb)/y['total_wire_game'],root_requests=regroots[a],registrations=len(l['files']),total_registration_bytes=r['request_bytes']+r['wire_bytes'],saved_wire_before_registration=(y['total_wire_game']-x['total_wire_game'])*N)
 return dict(counts=dict(ct),stats=stats,comparisons=ci,fields=['score_diff','NN_move_saving','CPU_game_saving','request_saving','total_wire_saving','priced_net_diff'],registration=amort,retention={k:dict(v) for k,v in ret.items()})
def main():
 ctx=setup();m=read(D/'CANDIDATES93.json');m['old']=read(P92/'CANDIDATES92.json');p=ctx['plan'];prior=set()
 for f,h in p['prior_locks'].items():
  assert sha(ROOT/f)==h
  for j in read(ROOT/f).get('jobs',[]):
   v=j.get('opening') if isinstance(j,dict) else None
   if isinstance(v,list) and len(v)==4 and all(type(a)==int and 0<=a<49 for a in v):prior.add(family(v))
 fresh=[family(j['opening']) for j in p['jobs']];assert len(fresh)==len(set(fresh))==88 and not set(fresh)&prior and len(prior)==p['prior_families']
 for file,commit in [('CANDIDATES93.json','21e7c20ac51f3bd9c3ecf8b2af68a2adceafdb83'),('MODEL93.json','013feaeedb206b8e6fa1c114b2ff753a113ff01e')]:
  assert subprocess.check_output(['git','show',commit+':'+str((D/file).relative_to(ROOT))])==(D/file).read_bytes()
 z=dict(overlap=dict(prior=len(prior),fresh=len(fresh),overlap=0),datasets={},arenas={})
 for s in ('HIST','TRAIN','TEST'):z['datasets'][s]=dataset(s,ctx);print(s,z['datasets'][s],flush=True)
 for s in ('CAL','ARENA'):z['arenas'][s]=arena(s,ctx,m);print(s,z['arenas'][s]['counts'],z['arenas'][s]['registration'],z['arenas'][s]['retention'],flush=True)
 z['sources']={f:sha(D/f) for f in ('PLAN93.json','CANDIDATES93.json','MODEL93.json','common93.py','runtime93.py','collect93.py','policy93.py','fit93.py','arena93.py','bridge93.py','select93.py','audit93.py')}
 (D/'AUDIT93.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n');print('AUDIT93 PASS',flush=True)
if __name__=='__main__':main()
