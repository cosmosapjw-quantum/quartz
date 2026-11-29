from paths87 import D,T,ROOT,read,sha
from data83 import raw
from audit_rapfi83 import a
from rapfi87 import e,x,gate,fit_data,PRICE
import collections as C,random,json,subprocess,numpy as np
def row(r,h,color,cap):
 side=1-2*(len(h)%2);q=side==color;aa,bb=a.v.orient(h,15);bd,g0=a.v.base(aa,bb,15)
 assert r['move'] in bd and r['player']==side and r['ply']==len(h) and r['role']==('Q' if q else 'B')
 z=r.get('partial');assert bool(z)==bool(q and g0 is None);assert not r.get('target')
 cap=cap if q else 128;assert r['selected_cap']==cap
 if z:
  bds=a.replay_proof(h,15,z)
  if z['cert'] is not None:assert r['kind']=='PARTIAL47' and r['move']==z['cert'] and r['original_move'] is None and not r['replacement'];a.vote(h,15,r,True,cap)
  else:
   a.vote(h,15,r,True,cap,r['original_move']);mv=a.v.changed(r['original_move'],r['votes'],bds,15);assert mv==r['move'] and r['replacement']==(mv!=r['original_move'])
 else:a.vote(h,15,r,q,cap)
 a.wave_audit(r,cap,q)
 t='Q' if q else 'B';c=C.Counter()
 for k in ('nn','cpu_ns','wall_ns'):assert type(r[k]) is int and r[k]>=0;c[t+k]+=r[k]
 c[t+'moves']+=1;c['moves']+=1
 return c
def term(g,h,color,cap):
 c=C.Counter()
 for r in g['rows']:
  c.update(row(r,h,color,cap));h=h+[r['move']]
 aa,bb,w=a.v.replay(h,15);assert g['history']==h and w==g['winner'] and (w or aa|bb==a.v.G[15][1]);assert g['nn']==c['Qnn']+c['Bnn'];c['score2']=1+color*w
 return c
def main():
 p=read(D/'RAPFI_PLAN87.json');m=read(D/'RAPFI_MODEL87.json');assert sha(p['binary'])==p['binary_sha256'] and sha(p['bridge'])==p['bridge_sha256']
 for q in p['assets']:assert sha(q['path'])==q['sha256']
 for q in p['prior_locks']:assert sha(ROOT/q['path'])==q['sha256']
 assert len({j['family'] for j in p['jobs']})==len(p['jobs'])
 assert subprocess.check_output(['git','show','f893aea2d84a2050882bb3f655e2166094dc2385:'+str((D/'RAPFI_MODEL87.json').relative_to(ROOT))])==(D/'RAPFI_MODEL87.json').read_bytes()
 pairs={};totals={};seen=set()
 for sp in ('TRAIN','CAL'):
  l=read(D/f'RAPFI_{sp}_LOCK.json');assert l['source']==sha(D/'rapfi87.py') and l['plan']==sha(D/'RAPFI_PLAN87.json') and m[sp.lower()+'_lock']==sha(D/f'RAPFI_{sp}_LOCK.json')
  total=C.Counter();pairs[sp]=[]
  for f in l['files']:
   assert sha(D/f['file'])==f['sha256'];ct=C.Counter()
   for ep in raw(D/f['file']):
    j,color=ep['job'],ep['color'];key=(j['id'],color);assert j in p['jobs'] and j['split']==sp and key not in seen;seen.add(key);h=j['opening'].copy();z=ep['pair'];found=False
    for i,r in enumerate(ep['screen']):
     row(r,h,color,96);ct['screen_nn']+=r['nn'];ct['screen_moves']+=1
     if r['role']=='Q' and r['nn']>0:
      assert i==len(ep['screen'])-1 and z and h==z['history'] and z['r96']==r;found=True;break
     h.append(r['move'])
    assert found==bool(z)
    if z:
     q=z['r80'];row(q,h,color,80);assert z['features']==x(h) and z['same']==(q['move']==r['move']);assert q['partial']['bounds']==r['partial']['bounds']
     c96=term(z['c96'],h+[r['move']],color,96);assert z['c96']['actor_nn']==c96['Qnn'] and z['c96']['payoff']==color*z['c96']['winner']
     if z['same']:assert z['c80']==z['c96'];c80=c96
     else:c80=term(z['c80'],h+[q['move']],color,96);assert z['c80']['actor_nn']==c80['Qnn'] and z['c80']['payoff']==color*z['c80']['winner']
     d=c80['score2']-c96['score2'];future=c80['Qnn']-c96['Qnn'];root=q['nn']-r['nn'];phys=q['nn']+z['c96']['nn']+(0 if z['same'] else z['c80']['nn'])
     assert z['delta']==[d,future+root] and z['future']==future and z['root']==root and z['physical']==phys
     ct['pairs']+=1;ct['pair_nn']+=phys;ct['continuations']+=1+int(not z['same']);pairs[sp].append((j['id'],z))
    ct['episodes']+=1
   assert dict(ct)==f['counts'];total.update(ct)
  assert dict(total)==l['counts'];totals[sp]=dict(total);print('ROOT',sp,dict(total),flush=True)
 f=fit_data(pairs['TRAIN'],pairs['CAL']);assert all(f[k]==m[k] for k in f)
 l=read(D/'RAPFI_ARENA_LOCK.json');assert l['model']==sha(D/'RAPFI_MODEL87.json') and l['source']==sha(D/'rapfi87.py') and l['plan']==sha(D/'RAPFI_PLAN87.json')
 fam=C.defaultdict(lambda:C.defaultdict(C.Counter));total=C.Counter();same=C.Counter()
 for f in l['files']:
  assert sha(D/f['file'])==f['sha256'];ct=C.Counter()
  for ep in raw(D/f['file']):
   assert set(ep)=={'Q80','Q96','ADAPT','SELECT'};g0=ep['Q96'];j,color=g0['job'],g0['color'];key=(j['id'],color);assert j in p['jobs'] and j['split']=='ARENA' and key not in seen;seen.add(key)
   for k,g in ep.items():
    mode=m['selected'] if k=='SELECT' else k;assert g['mode']==mode and g['job']==j and g['color']==color;h=j['opening'].copy();c=C.Counter()
    for r in g['rows']:
     q=1-2*(len(h)%2)==color;xx=x(h);mod=m['model'];mu=[sum(t*M[i] for t,M in zip(xx,mod['M']))*mod['scale'][i] for i in (0,1)]
     use=mu[0]>=0 and mu[0]-PRICE*mu[1]>0;assert use==gate(mod,h)
     cap=80 if q and (mode=='Q80' or mode=='ADAPT' and use) else 96;assert r['budget87']==(cap if q else 128)
     c.update(row(r,h,color,cap));c['low']+=int(q and cap==80);c['low_paid']+=int(q and cap==80 and r['nn']>0);h.append(r['move'])
    aa,bb,w=a.v.replay(h,15);assert w==g['winner'] and g['history']==h and g['score2']==1+color*w and g['nn']==c['Qnn']+c['Bnn']
    c['games']=1;c['score2']=g['score2'];fam[j['id']][k].update(c);ct['games']+=1;ct['moves']+=c['moves'];ct['nn']+=g['nn'];same[k]+=all(g[f]==g0[f] for f in ('history','score2','nn'))
   ct['episodes']+=1
  assert dict(ct)==f['counts'];total.update(ct)
 assert dict(total)==l['counts'] and len(seen)==len(p['jobs'])*2
 def stat(c):return dict(games=c['games'],score=c['score2']/2/c['games'],nn_game=c['Qnn']/c['games'],nn_move=c['Qnn']/c['Qmoves'],own_nn=c['Qnn'],own_moves=c['Qmoves'],cpu_ms_game=c['Qcpu_ns']/c['games']/1e6,low=c['low'],low_paid=c['low_paid'])
 def agg(ids):
  out=C.defaultdict(C.Counter)
  for i in ids:
   for k,c in fam[i].items():out[k].update(c)
  return {k:stat(c) for k,c in out.items()}
 ids=list(fam);s=agg(ids);rng=random.Random(87);ds={k:[] for k in s if k!='Q96'}
 for i in range(4000):
  u=agg(rng.choices(ids,k=len(ids)))
  for k in ds:ds[k].append([u[k]['score']-u['Q96']['score'],1-u[k]['nn_game']/u['Q96']['nn_game'],1-u[k]['nn_move']/u['Q96']['nn_move']])
 out=dict(root=totals,arena=dict(total),stats=s,same_q96=dict(same),ci={k:np.quantile(v,[.025,.975],axis=0).tolist() for k,v in ds.items()},fit_replayed=True,proof=dict(a.CT))
 (D/'RAPFI_AUDIT87.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('RAPFI_AUDIT',json.dumps(out),flush=True)
if __name__=='__main__':main()
