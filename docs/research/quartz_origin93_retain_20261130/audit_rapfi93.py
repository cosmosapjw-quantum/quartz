from paths93 import *
from rapfi93 import setup,verify,fit_data,gate,x,e,PRICE,ARMS
from audit_rapfi88 import row as oldrow,a
import numpy as np,json,gzip,collections as C,subprocess
def readrows(sp):
 l=read(D/f'RAPFI_{sp}_LOCK.json');assert l['plan']==sha(D/'RAPFI_PLAN93.json') and l['source']==sha(D/'rapfi93.py')
 for z in l['files']:
  p=D/z['file'];assert sha(p)==z['sha256'];yield from e.raw(p)
def row(r,h,j,color,mode,model=None):
 side=1-2*(len(h)%2);q=side==color;assert r['ply']==len(h) and r['player']==side and r['move'] not in h and 0<=r['move']<225 and r['role']==('Q' if q else 'B')
 if not q or not mode.startswith('POST'):
  oldrow(r,h,color,int(mode[1:]) if q else 128)
 else:
  z=r['receipt'];verify(z,h,j);assert r['move']==z['best'] and r['nn']==z['NN_calls'] and r['post93']==z.get('post93')
  b,p=a.v.orient(h,15);base,g0=a.v.base(b,p,15);assert r['move'] in base
  if g0 is not None:assert z['proof']['gate']==g0==r['move'] and r['nn']==0
  else:
   bd=a.replay_proof(h,15,z['partial'])
   if z['partial']['cert'] is not None:assert z['partial']['cert']==r['move'] and r['nn']==0
   else:
    assert r['move']==a.v.changed(z['original_move'],e.votes(z['result']),bd,15)
    pre=r['post93']['prefix'];assert r['post93']['buy']==(mode=='POST_ALWAYS' or mode=='POST_LEARN' and gate(model,pre))
    assert pre['root_nn']<=r['nn']<=96
def term(g,h,j,color,mode,model=None):
 h=h.copy();c=C.Counter()
 for r in g['rows']:
  _,side,w=e.replay(h,'freestyle');assert w is None;row(r,h,j,color,mode,model);h.append(r['move']);c['nn']+=r['nn'];c['moves']+=1
  if side==color:
   c['own_nn']+=r['nn'];c['own_moves']+=1;c['cpu']+=r['cpu_ns'];c['post']+=int(r.get('post93') is not None);c['buy']+=int(bool(r.get('post93',{} ) and r['post93']['buy']))
 _,_,w=a.v.replay(h,15);assert g['history']==h and g['winner']==w and g['nn']==c['nn']
 c['score2']=1+color*w;c['games']=1;return c
def dataset(sp,p):
 ct=C.Counter();rs=[];seen=set()
 for ep in readrows(sp):
  j,color=ep['job'],ep['color'];key=(j['id'],color);assert j in p['jobs'] and j['split']==sp and key not in seen;seen.add(key);h=j['opening'].copy()
  for i,r in enumerate(ep['screen']):
   row(r,h,j,color,'Q64');ct['screen_nn']+=r['nn']
   if r['role']=='Q' and r['nn']>0:assert i==len(ep['screen'])-1 and ep['pair'] and ep['pair']['history']==h;break
   h.append(r['move'])
  z=ep['pair']
  if z:
   lo,hi=z['lo'],z['hi'];row(lo,h,j,color,'POST_STOP');row(hi,h,j,color,'POST_ALWAYS')
   assert lo['nn']==ep['screen'][-1]['nn'] and lo['move']==ep['screen'][-1]['move'] and lo['post93']['prefix']==hi['post93']['prefix'] and z['features']==x(lo['post93']['prefix'])
   c0=term(z['cont0'],h+[lo['move']],j,color,'Q96');c1=term(z['cont1'],h+[hi['move']],j,color,'Q96')
   assert z['same']==(lo['move']==hi['move'])
   for c,g in ((c0,z['cont0']),(c1,z['cont1'])):assert c['own_nn']==g['actor_nn'] and c['score2']-1==g['payoff']
   assert z['delta']==[c1['score2']-c0['score2'],hi['nn']-lo['nn']+c1['own_nn']-c0['own_nn']]
   phys=lo['nn']+hi['nn']+c0['nn']+(0 if z['same'] else c1['nn']);assert z['nn']==phys
   ct['pairs']+=1;ct['pair_nn']+=phys;ct['continuations']+=1+int(not z['same']);rs.append((j['family'],z))
  ct['episodes']+=1
 assert seen=={(j['id'],c) for j in p['jobs'] if j['split']==sp for c in (1,-1)}
 assert dict(ct)==read(D/f'RAPFI_{sp}_LOCK.json')['counts'];return dict(ct),rs
def main():
 p=setup();m=read(D/'RAPFI_MODEL93.json')
 for z in p['prior_locks']:assert sha(ROOT/z['path'])==z['sha256']
 assert len({j['family'] for j in p['jobs']})==44
 assert subprocess.check_output(['git','show','e500389d438f9a33aef0928f3e3d141bdeb71aeb:'+str((D/'RAPFI_MODEL93.json').relative_to(ROOT))])==(D/'RAPFI_MODEL93.json').read_bytes()
 t,tr=dataset('TRAIN',p);c,ca=dataset('CAL',p);z=fit_data(tr,ca);assert all(m[k]==v for k,v in z.items())
 l=read(D/'RAPFI_ARENA_LOCK.json');assert l['model']==sha(D/'RAPFI_MODEL93.json')
 fam=C.defaultdict(lambda:C.defaultdict(C.Counter));ct=C.Counter();seen=set();same=C.Counter();differ=C.Counter()
 for ep in readrows('ARENA'):
  g=ep['Q64'];j,color=g['job'],g['color'];key=(j['id'],color);assert j in p['jobs'] and j['split']=='ARENA' and key not in seen;seen.add(key)
  for arm,v in ep.items():
   mode=m['selected'] if arm=='SELECT' else arm;assert v['mode']==mode and v['job']==j and v['color']==color
   q=term(v,j['opening'],j,color,mode,m['model']);assert v['score2']==q['score2']
   fam[j['id']][arm].update(q);ct['games']+=1;ct['moves']+=q['moves'];ct['nn']+=q['nn']
   same[arm]+=all(v[k]==g[k] for k in ('history','score2','nn'));differ[arm]+=v['score2']!=g['score2']
  ct['episodes']+=1
 assert dict(ct)==l['counts'] and len(seen)==48
 def stat(c):
  return dict(games=c['games'],score=c['score2']/(2*c['games']),nn_game=c['own_nn']/c['games'],nn_move=c['own_nn']/c['own_moves'],own_nn=c['own_nn'],own_moves=c['own_moves'],cpu_ms_game=c['cpu']/1e6/c['games'],post=c['post'],buy=c['buy'])
 def agg(ids):
  out=C.defaultdict(C.Counter)
  for i in ids:
   for arm,v in fam[i].items():out[arm].update(v)
  return {a:stat(c) for a,c in out.items()}
 ids=list(fam);s=agg(ids);rng=np.random.default_rng(93);bb={a:[] for a in s}
 for _ in range(4000):
  r=agg(rng.choice(ids,len(ids),replace=True))
  for arm,v in r.items():
   q=r['Q64'];b=r['Q96'];bb[arm].append([v['score']-q['score'],1-v['nn_move']/q['nn_move'],2*(v['score']-q['score'])-PRICE*(v['nn_game']-q['nn_game']),v['score']-b['score'],1-v['nn_move']/b['nn_move']])
 out=dict(train=t,cal=c,arena=dict(ct),stats=s,ci={a:np.quantile(v,[.025,.975],axis=0).tolist() for a,v in bb.items()},fields=['score_diff_vs_Q64','NNUE_move_saving_vs_Q64','net_vs_Q64','score_diff_vs_Q96','NNUE_move_saving_vs_Q96'],same_q64=dict(same),discord_q64=dict(differ),refit=True)
 (D/'RAPFI_AUDIT93.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('RAPFI AUDIT',json.dumps(out),flush=True)
if __name__=='__main__':main()
