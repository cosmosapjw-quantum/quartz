"""Raw independent-coordinate game reconstruction, both deterministic PDL identities, paired family inference."""
from paths91 import *
import json,gzip,collections as C,subprocess
import numpy as np
def winner(h):
 b={}
 for i,m in enumerate(h):
  assert 0<=m<49 and m not in b
  p=1-2*(i%2);b[m]=p;y,x=divmod(m,7)
  for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
   n=1
   for s in (1,-1):
    yy,xx=y+s*dy,x+s*dx
    while 0<=yy<7 and 0<=xx<7 and b.get(7*yy+xx)==p:
     n+=1;yy+=s*dy;xx+=s*dx
   if n>=4:
    assert i==len(h)-1
    return p
 return 0 if len(h)==49 else None
def receipt(r,ct):
 cc=r['cache_receipt'];ks=[(a,b,p,tuple(m)) for a,b,p,m in cc['keys']];seen=set();hits=[]
 for i,k in enumerate(ks):
  if k in seen:hits.append(i)
  seen.add(k)
 assert len(seen)==r['actual_nn']==cc['physical'] and hits==cc['hit_indices'] and len(ks)==cc['logical']==cc['physical']+cc['hits']
 ct['cache_keys']+=len(ks);ct['move_receipts']+=1;ct['move_physical']+=r['actual_nn']
def game(g,start,ct):
 h=list(start);nn=own=0
 for r in g['rows']:
  assert r['history']==h and winner(h) is None and r['played'] not in h
  side=1-2*(len(h)%2);assert r['player']==side and (r['arm']=='Q')==(side==g['color'])
  receipt(r,ct);nn+=r['actual_nn'];own+=r['actual_nn'] if side==g['color'] else 0
  h.append(r['played'])
 w=winner(h);assert w is not None and g['history']==h and w==g['winner'] and g['payoff']==w*g['color'] and g['score2']==1+g['payoff']
 assert g['nn']==nn and g['own_nn']==own
 ct['games']+=1
def stream(sp):
 l=read(D/f'{sp}_LOCK.json');assert l['plan']==sha(D/'PLAN91.json') and l['binary']==sha(T/'mcts_demo')
 for k,f in [('runner','arena91.py' if sp in ('CAL','ARENA') else 'collect91.py'),('common','common91.py'),('bridge','bridge91.py')]:assert l[k]==sha(D/f)
 if sp in ('CAL','ARENA'):
  assert l['policy']==sha(D/'policy91.py') and l['candidates']==sha(D/'CANDIDATES91.json')
  assert l['model']==(sha(D/'MODEL91.json') if sp=='ARENA' else None)
 else:assert l['ga']==sha(D/'GA91.json')
 for f in l['files']:
  p=D/f['file'];assert sha(p)==f['sha256'];yield from map(json.loads,gzip.open(p,'rt'))
def vec(g):
 q=[r for r in g['rows'] if r['arm']=='Q']
 return np.array([1,g['score2']/2,g['own_nn'],len(q),sum(r['cpu_ns'] for r in q)/1e6,sum(r['wall_ns'] for r in q)/1e6,sum(r['wire_bytes'] for r in q)])
def stat(a):
 n,y,nn,m,c,w,z=map(float,a);return dict(games=int(n),score=y/n,own_nn=int(nn),own_moves=int(m),nn_game=nn/n,nn_move=nn/m,cpu_ms_game=c/n,wall_ms_game=w/n,wire_game=z/n)
def dataset(sp):
 p=read(D/'PLAN91.json');l=read(D/f'{sp}_LOCK.json');ct=C.Counter();seen=set();diag=C.defaultdict(C.Counter);families=C.defaultdict(lambda:np.zeros((2,7)));contrib=[]
 for ep in stream(sp):
  j=ep['job'];key=(j['id'],ep['seed'],ep['color']);assert key not in seen;seen.add(key)
  assert j in (p['hist_jobs'] if sp=='HIST' else p['jobs']) and j['split']==sp
  g,t=ep['base_game'],ep['teacher_game'];game(g,j['opening'],ct);game(t,j['opening'],ct)
  for i,(tag,v) in enumerate((('G',g),('T',t))):
   h=[tuple(r['history']) for r in v['rows'] if r['arm']=='Q'];cv=[tuple(r['history']) for r in ep['roots']+ep['zeros'] if tag in r['occ']]
   assert len(cv)==len(set(cv)) and set(cv)==set(h)
   ct[tag+'_turns']+=len(h);families[j['id']][i]+=vec(v)
  assert len({tuple(r['history']) for r in ep['roots']+ep['zeros']})==len(ep['roots'])+len(ep['zeros'])
  sums={'G':0,'T':0};program=0;continuation=0;np0=0
  for r in ep['roots']:
   assert r['seed']==ep['seed'] and r['color']==ep['color'] and r['family']==json.dumps(j['family'],separators=(',',':'))
   h=r['history'];assert set(r['cont'])=={str(v['a']) for v in r['choices'].values()}
   program+=r['prefix']['actual_nn']+sum(v['actual_nn'] for v in r['native'].values());np0+=len(r['native'])
   for a,cs in r['cont'].items():
    assert set(cs)=={'GEOM','FULL_G'}
    for mode,v in cs.items():
     assert v['forced']==int(a) and v['color']==ep['color'] and v['mode']==mode
     game(v,h+[int(a)],ct);continuation+=v['nn']
   b=r['choices']['GEOM']
   for mode in ('GEOM','FULL_G'):
    bc=r['cont'][str(b['a'])][mode]
    for name,v in r['choices'].items():
     if name=='GEOM':continue
     cc=r['cont'][str(v['a'])][mode];dy=cc['payoff']-bc['payoff'];dn=v['nn']-b['nn']+cc['own_nn']-bc['own_nn'];assert r['contrasts'][mode][name]==[dy,dn]
     for o in r['occ']:
      k=o+'/'+mode+'/'+name;z=diag[k];z['roots']+=1;z['positive']+=int(100*dy-dn>0);z['negative']+=int(100*dy-dn<0);z['payoff_gain']+=int(dy>0);z['payoff_loss']+=int(dy<0);z['net100']+=100*dy-dn
     if name=='FULL_G':
      tag='G' if mode=='FULL_G' else 'T'
      if tag in r['occ']:
       sums[tag]+=100*dy-dn
       if dy or dn:
        contrib.append(dict(job=j['id'],seed=r['seed'],color=r['color'],history=h,tag=tag,mode=mode,deltaY=dy,deltaN=dn,k=b['k'],same_action=v['a']==b['a'],teacher=r['choices']['FULL_G']))
  for r in ep['zeros']:program+=r.get('program_nn',0)
  n=100*(t['payoff']-g['payoff'])-(t['own_nn']-g['own_nn'])
  assert n==sums['G']==sums['T']==ep['telescope']['lhs']==ep['telescope']['G']==ep['telescope']['T']
  assert program==ep['counts']['program_nn'] and continuation==ep['counts']['continuation_nn'] and np0==ep['counts']['native_programs']
  total=program+continuation+g['nn']+t['nn']+ep['counts']['verification_nn']
  assert total==ep['counts']['physical']
  ct['physical']+=total;ct['program_nn']+=program;ct['continuation_nn']+=continuation;ct['native_programs']+=np0;ct['roots']+=len(ep['roots']);ct['zeros']+=len(ep['zeros']);ct['episodes']+=1
  ct['payoff_changed']+=int(g['payoff']!=t['payoff']);ct['payoff_gains']+=int(t['payoff']>g['payoff']);ct['payoff_losses']+=int(t['payoff']<g['payoff']);ct['net100']+=n
 expected={(j['id'],seed,c) for j in (p['hist_jobs'] if sp=='HIST' else p['jobs']) if j['split']==sp for seed in p['seeds'] for c in (1,-1)}
 assert seen==expected and len(seen)==l['counts']['episodes']
 assert all(ct[k]==l['counts'][k] for k in ('episodes','roots','zeros','G_turns','T_turns','program_nn','continuation_nn','native_programs','games','physical'))
 a=sum(families.values());return dict(counts=dict(ct),stats={'GEOM':stat(a[0]),'FULL_G':stat(a[1])},diagnostics={k:dict(v) for k,v in diag.items()},contributions=contrib)
def effect(a,b):
 return np.stack([a[...,1]/a[...,0]-b[...,1]/b[...,0],1-(a[...,2]/a[...,0])/(b[...,2]/b[...,0]),1-(a[...,2]/a[...,3])/(b[...,2]/b[...,3]),1-(a[...,4]/a[...,0])/(b[...,4]/b[...,0]),1-(a[...,5]/a[...,0])/(b[...,5]/b[...,0]),1-(a[...,6]/a[...,0])/(b[...,6]/b[...,0]),2*(a[...,1]/a[...,0]-b[...,1]/b[...,0])-.01*(a[...,2]/a[...,0]-b[...,2]/b[...,0])],axis=-1)
def arena(sp):
 l=read(D/f'{sp}_LOCK.json');p=read(D/'PLAN91.json');names=l['arms'];fams={};seen=set();ct=C.Counter();rescue=C.defaultdict(C.Counter)
 for ep in stream(sp):
  assert set(ep)==set(names);a=ep['COMPACT_GEOM'];j=a['job'];key=(j['id'],a['seed'],a['color']);assert key not in seen and j in p['jobs'] and j['split']==sp;seen.add(key)
  for name,g in ep.items():
   assert g['job']==j and (g['seed'],g['color'])==key[1:];game(g,j['opening'],ct)
   fams.setdefault(j['id'],{}).setdefault(name,np.zeros(7));fams[j['id']][name]+=vec(g)
   for r in g['rows']:
    if r['arm']!='Q':continue
    if name=='COMPACT_T':
     u=r.get('teacher91',{});rescue[name]['rescued']+=int(u.get('rescued',False));rescue[name]['fallback']+=sum(not x['native'] for x in r.get('geom89',{}).get('decisions',[]));rescue[name]['native']+=sum(x['native'] for x in r.get('geom89',{}).get('decisions',[]))
    if 'rescue91' in r:rescue[name][r['rescue91']['mode']]+=1
  a,t,c=(ep[x] for x in ('FULL_G','NATIVE_T','COMPACT_T'))
  assert all(a[k]==t[k]==c[k] for k in ('history','payoff','score2','nn','own_nn'))
  for x,y,z in zip(a['rows'],t['rows'],c['rows']):
   assert all(x.get(k)==y.get(k)==z.get(k) for k in ('history','played','cap','actual_nn','cache_receipt'))
   if x['arm']=='Q' and 'prefix87' in x:
    assert y['geom89']==z['geom89'] and y['teacher91']==z['teacher91']
    assert x['prefix87']['trace']==[{k:v for k,v in q.items() if k!='rescued91'} for q in y['prefix87']['trace']]
    assert x['prefix87']['trace'][-1]['paths']==z['prefix87']['paths']
  ct['pairs']+=1
 assert seen=={(j['id'],seed,c) for j in p['jobs'] if j['split']==sp for seed in p['seeds'] for c in (1,-1)}
 assert ct['games']==l['counts']['games'] and ct['move_receipts']==l['counts']['moves'] and ct['move_physical']==l['counts']['physical'] and ct['pairs']==l['counts']['episodes']
 ids=sorted(fams);a=np.array([[fams[f][k] for k in names] for f in ids]);total=a.sum(axis=0)
 rng=np.random.default_rng(p['bootstrap_seed']);ix=rng.integers(len(ids),size=(p['bootstrap_reps'],len(ids)));boot=a[ix].sum(axis=1)
 w=rng.exponential(size=(p['bootstrap_reps'],len(ids)));w/=w.sum(axis=1,keepdims=True);bb=np.einsum('rf,fak->rak',w,a)
 pairs=[(k,'COMPACT_GEOM') for k in names if k!='COMPACT_GEOM']+[('COMPACT_T','FULL_G'),('COMPACT_T','NATIVE_T'),('COMPACT_GEOM','KX5'),('COMPACT_T','KX5')]
 sel=read(D/'MODEL91.json')['selected']
 if sel!='COMPACT_T':pairs.append((sel,'COMPACT_T'))
 out={}
 for x,y in pairs:
  i,j=names.index(x),names.index(y);d=effect(total[i],total[j]);s=effect(boot[:,i],boot[:,j]);b=effect(bb[:,i],bb[:,j])
  lo,hi=np.quantile(s,[.025,.975],axis=0)
  out[x+'_vs_'+y]=dict(point=d.tolist(),lo=lo.tolist(),hi=hi.tolist(),prob_positive_net=float(np.mean(b[:,6]>0)),prob_joint=float(np.mean((b[:,0]>=-.05)&(b[:,2]>=.30))))
 return dict(counts=dict(ct),families=len(ids),stats={k:stat(total[i]) for i,k in enumerate(names)},rescue={k:dict(v) for k,v in rescue.items()},comparisons=out,fields=['score_diff','NN_game_saving','NN_move_saving','CPU_saving','wall_saving','wire_saving','priced_utility_diff'])
def main():
 p=read(D/'PLAN91.json');prior=set()
 for name,commit in [('CANDIDATES91.json','aa764599a518b5063fc302c52ee123e18f8e2324'),('MODEL91.json','51cbdd7c0ef614bf45c851d2b4e6b31d8059b68e')]:
  assert subprocess.check_output(['git','show',commit+':'+str((D/name).relative_to(ROOT))],cwd=ROOT)==(D/name).read_bytes()
 for f,h in p['prior_locks'].items():
  assert sha(ROOT/f)==h
  for j in read(ROOT/f).get('jobs',[]):
   v=j.get('opening') if isinstance(j,dict) else None
   if isinstance(v,list) and len(v)==4 and all(type(a)==int and 0<=a<49 for a in v):prior.add(family(v))
 fresh=[family(j['opening']) for j in p['jobs']];assert len(fresh)==len(set(fresh))==120 and not set(fresh)&prior
 assert len(prior)==p['prior_families']
 z=dict(overlap=dict(prior=len(prior),fresh=len(fresh),overlap=0),datasets={s:dataset(s) for s in ('HIST','TRAIN','TEST')},arenas={s:arena(s) for s in ('CAL','ARENA')},sources={f:sha(D/f) for f in ('PLAN91.json','GA91.json','MODEL91.json','CANDIDATES91.json','collect91.py','arena91.py','policy91.py','fit91.py','common91.py','bridge91.py','select91.py','audit91.py')})
 (D/'AUDIT91.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 for k,v in z['datasets'].items():print(k,v['counts'],v['stats'])
 for k,v in z['arenas'].items():
  print(k,v['counts'],v['rescue'])
  for a,x in v['stats'].items():print(a,x)
 print('AUDIT PASS')
if __name__=='__main__':main()
