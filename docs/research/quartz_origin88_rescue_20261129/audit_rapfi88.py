from paths88 import D,T,ROOT,read,sha
from data83 import raw
from audit_rapfi83 import a
from rapfi88 import e,history,fit_data,PRICE,ARMS
import collections as C,random,json,subprocess,numpy as np
def row(r,h,color,cap):
 side=1-2*(len(h)%2);q=side==color;aa,bb=a.v.orient(h,15);bd,g0=a.v.base(aa,bb,15)
 assert r['move'] in bd and r['player']==side and r['ply']==len(h) and r['role']==('Q' if q else 'B')
 z=r.get('partial');assert bool(z)==bool(q and g0 is None);assert not r.get('target')
 request=cap if q else 128;assert r['budget88']==request
 table=request if isinstance(request,list) else None
 if table:
  cap=128 if g0 is not None else 256 if z and z['cert'] is not None else table[r['native']['bin']]
 else:cap=request
 assert r['selected_cap']==cap
 if z:
  bds=a.replay_proof(h,15,z)
  if z['cert'] is not None:assert r['kind']=='PARTIAL47' and r['move']==z['cert'] and r['original_move'] is None and not r['replacement'];a.vote(h,15,r,True,cap)
  else:
   a.vote(h,15,r,True,cap,r['original_move']);mv=a.v.changed(r['original_move'],r['votes'],bds,15);assert mv==r['move'] and r['replacement']==(mv!=r['original_move'])
 else:a.vote(h,15,r,q,cap)
 if table and r['nn']>0:
  x=r['native'];assert x['requested_cap'] is None and x['horizons']==table and x['cap']==cap and x['locked']
  def leader(vs):return max(range(len(vs)),key=lambda i:(vs[i][1],i))
  def dist(vs):
   i=leader(vs);return min((vs[i][1]-n+int(j<i) for j,(m,n) in enumerate(vs) if j!=i),default=None)
  v0=x['prefix_votes'];v1=x['probe_votes'];i=leader(v1);dv=dist(v1)
  bin=int(i!=0)+2*int(v0[leader(v0)][0]!=v1[i][0])+4*int(dv is None or dv>=8);assert bin==x['bin'] and cap==table[bin]
  n=sum(v for m,v in v0);nn=x['prefix_nn'];dd=dist(v0);probe=x['probe_wave'];assert 0<probe<=len(x['waves'])
  for i,w in enumerate(x['waves']):
   bn,bnn,bd,an,ann,ad,target,vcap=w;assert (bn,bnn,bd)==(n,nn,dd)
   hcap=256 if i<probe else cap
   if i<probe:assert n<32 and nn<32
   assert target==hcap-nn and vcap==min(8,hcap-n) and 0<=ann-nn<=target and 0<=an-n<=vcap and dd is not None and dd>0 and dd<=hcap-n
   n,nn,dd=an,ann,ad
   if i+1==probe:assert n==sum(v for m,v in v1) and nn==x['probe_nn'] and dd==dist(v1) and (n>=32 or nn>=32) and n<=39
   a.CT['waves']+=1
  assert (n,nn,dd)==(r['visits'],r['nn'],dist(x['votes']));a.CT['wave_receipts']+=1
 else:a.wave_audit(r,cap,q)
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
 p=read(D/'RAPFI_PLAN88.json');m=read(D/'RAPFI_MODEL88.json');assert sha(p['binary'])==p['binary_sha256'] and sha(p['bridge'])==p['bridge_sha256']
 for q in p['assets']:assert sha(q['path'])==q['sha256']
 for q in p['prior_locks']:assert sha(ROOT/q['path'])==q['sha256']
 assert len({j['family'] for j in p['jobs']})==len(p['jobs'])
 assert subprocess.check_output(['git','show','6792056c0d69396153995889f1fa44e64125ed86:'+str((D/'RAPFI_MODEL88.json').relative_to(ROOT))])==(D/'RAPFI_MODEL88.json').read_bytes()
 pairs={};totals={};seen=set()
 for sp in ('TRAIN','CAL'):
  l=read(D/f'RAPFI_{sp}_LOCK.json');assert l['source']==sha(D/'rapfi88.py') and l['plan']==sha(D/'RAPFI_PLAN88.json') and m[sp.lower()+'_lock']==sha(D/f'RAPFI_{sp}_LOCK.json')
  total=C.Counter();pairs[sp]=[]
  for f in l['files']:
   assert sha(D/f['file'])==f['sha256'];ct=C.Counter()
   for ep in raw(D/f['file']):
    j,color=ep['job'],ep['color'];key=(j['id'],color);assert j in p['jobs'] and j['split']==sp and key not in seen;seen.add(key);h=j['opening'].copy();z=ep['pair'];found=False
    for i,r in enumerate(ep['screen']):
     row(r,h,color,96);ct['screen_nn']+=r['nn'];ct['screen_moves']+=1
     if r['role']=='Q' and r['nn']>0:
      assert i==len(ep['screen'])-1 and z and h==z['history'] and z['caps']['96']==r;found=True;break
     h.append(r['move'])
    assert found==bool(z)
    if z:
     assert set(z['caps'])=={'64','80','96'} and z['bin']==r['native']['bin']
     for k,q0 in z['caps'].items():
      if k!='96':row(q0,h,color,int(k))
      assert q0['native']['bin']==z['bin'] and q0['native']['probe_votes']==r['native']['probe_votes'] and q0['native']['probe_nn']==r['native']['probe_nn'] and q0['partial']['bounds']==r['partial']['bounds']
     assert set(z['cont'])=={str(v['move']) for v in z['caps'].values()}
     cs={}
     for k,g in z['cont'].items():
      c=term(g,h+[int(k)],color,96);assert g['actor_nn']==c['Qnn'] and g['payoff']==color*g['winner'];cs[k]=c
     c96=cs[str(r['move'])]
     for k,v in z['caps'].items():
      cc=cs[str(v['move'])];assert z['delta'][k]==[cc['score2']-c96['score2'],cc['Qnn']-c96['Qnn']+v['nn']-r['nn']]
     phys=z['caps']['64']['nn']+z['caps']['80']['nn']+sum(v['nn'] for v in z['cont'].values());assert phys==z['physical']
     ct['pairs']+=1;ct['pair_nn']+=phys;ct['continuations']+=len(z['cont']);pairs[sp].append((j['id'],z))
    ct['episodes']+=1
   assert dict(ct)==f['counts'];total.update(ct)
  assert dict(total)==l['counts'];totals[sp]=dict(total);print('ROOT',sp,dict(total),flush=True)
 hist,locks=history();assert locks==m['history_locks'];f=fit_data(pairs['TRAIN'],pairs['CAL'],hist,p);assert all(f[k]==m[k] for k in f)
 l=read(D/'RAPFI_ARENA_LOCK.json');assert l['model']==sha(D/'RAPFI_MODEL88.json') and l['source']==sha(D/'rapfi88.py') and l['plan']==sha(D/'RAPFI_PLAN88.json')
 fam=C.defaultdict(lambda:C.defaultdict(C.Counter));total=C.Counter();same=C.Counter()
 for f in l['files']:
  assert sha(D/f['file'])==f['sha256'];ct=C.Counter()
  for ep in raw(D/f['file']):
   assert set(ep)==set(ARMS);g0=ep['Q96'];j,color=g0['job'],g0['color'];key=(j['id'],color);assert j in p['jobs'] and j['split']=='ARENA' and key not in seen;seen.add(key)
   for k,g in ep.items():
    mode=m['selected'] if k=='SELECT' else k;assert g['mode']==mode and g['job']==j and g['color']==color;h=j['opening'].copy();c=C.Counter()
    for r in g['rows']:
     q=1-2*(len(h)%2)==color;cap=m['table'] if mode=='ADAPT' else p['hedge'] if mode=='HEDGE' else int(mode[1:])
     c.update(row(r,h,color,cap))
     if q and r['nn']>0:c['cap'+str(r['selected_cap'])]+=1
     h.append(r['move'])
    aa,bb,w=a.v.replay(h,15);assert w==g['winner'] and g['history']==h and g['score2']==1+color*w and g['nn']==c['Qnn']+c['Bnn']
    c['games']=1;c['score2']=g['score2'];fam[j['id']][k].update(c);ct['games']+=1;ct['moves']+=c['moves'];ct['nn']+=g['nn'];same[k]+=all(g[f]==g0[f] for f in ('history','score2','nn'))
   ct['episodes']+=1
  assert dict(ct)==f['counts'];total.update(ct)
 assert dict(total)==l['counts'] and len(seen)==len(p['jobs'])*2
 def stat(c):return dict(games=c['games'],score=c['score2']/2/c['games'],nn_game=c['Qnn']/c['games'],nn_move=c['Qnn']/c['Qmoves'],own_nn=c['Qnn'],own_moves=c['Qmoves'],cpu_ms_game=c['Qcpu_ns']/c['games']/1e6,cap_hist={k:c['cap'+str(k)] for k in (64,80,96)})
 def agg(ids):
  out=C.defaultdict(C.Counter)
  for i in ids:
   for k,c in fam[i].items():out[k].update(c)
  return {k:stat(c) for k,c in out.items()}
 ids=list(fam);s=agg(ids);rng=random.Random(88);ds={k:[] for k in s if k!='Q96'}
 for i in range(4000):
  u=agg(rng.choices(ids,k=len(ids)))
  for k in ds:ds[k].append([u[k]['score']-u['Q96']['score'],1-u[k]['nn_game']/u['Q96']['nn_game'],1-u[k]['nn_move']/u['Q96']['nn_move']])
 out=dict(root=totals,arena=dict(total),stats=s,same_q96=dict(same),ci={k:np.quantile(v,[.025,.975],axis=0).tolist() for k,v in ds.items()},fit_replayed=True,proof=dict(a.CT))
 (D/'RAPFI_AUDIT88.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('RAPFI_AUDIT',json.dumps(out),flush=True)
if __name__=='__main__':main()
