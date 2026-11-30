"""Independent coordinate replay, exact retained provenance, stage labels, frozen policy and matched-game audit."""
from paths92 import *
from common92 import setup,stage_reads,initial_stop,full_teacher
from policy92 import prepared,geom_stop,run_path,diff,callback
from audit91 import game,receipt
from live92 import compare
from fit92 import load,estimate,fit
import json,gzip,collections as C,subprocess,functools,math
import numpy as np
def git(*a):return subprocess.check_output(['git','-C',str(ROOT),*a])
def stream(sp):
 l=read(D/f'{sp}_LOCK.json');assert l['plan']==sha(D/'PLAN92.json')
 arena=sp in ('CAL','ARENA')
 assert l['binary']==sha(T/('mcts_native92' if arena else 'mcts_frozen91'))
 runner='arena92_final.py' if sp=='ARENA' else 'arena92.py' if sp=='CAL' else 'collect92.py'
 assert l['runner']==sha(D/runner) and l['common']==sha(D/'common92.py')
 if arena:
  assert l['candidates']==sha(D/'CANDIDATES92.json') and l['policy']==sha(D/'policy92.py') and l['bridge']==sha(D/'bridge92.py')
  assert l['model']==(sha(D/'MODEL92.json') if sp=='ARENA' else None)
 for f in l['files']:
  p=D/f['file'];assert sha(p)==f['sha256']
  yield from map(json.loads,gzip.open(p,'rt'))
@functools.lru_cache(maxsize=3)
def retained_file(path,h):
 p=ROOT/path;assert sha(p)==h
 return list(map(json.loads,gzip.open(p,'rt')))
@functools.lru_cache(maxsize=3)
def old_arena(seed):
 out={}
 for f in read(P91/'ARENA_LOCK.json')['files']:
  if f['seed']!=seed:continue
  p=P91/f['file'];assert sha(p)==f['sha256']
  for e in map(json.loads,gzip.open(p,'rt')):
   g=e['COMPACT_GEOM'];key=(g['job']['id'],g['color']);assert key not in out
   out[key]=dict(G=g,T=e['COMPACT_T'])
 return out
def dataset(sp,ctx):
 l=read(D/f'{sp}_LOCK.json');p=ctx['plan'];ct=C.Counter();seen=set();delta=C.Counter();diag=C.defaultdict(C.Counter);terminal=C.Counter();sample=[]
 for e in stream(sp):
  j=e['job'];seed=e['seed'];color=e['color'];key=(e['source'],j['id'],seed,color);assert key not in seen;seen.add(key)
  games=e['games'];old=None
  if sp=='RETAINED':
   z=e['old_ref'];old=retained_file(z['file'],z['sha256'])[z['line']]
   assert old['job']==j and old['seed']==seed and old['color']==color and old['zeros']==e['zeros']
   assert games==dict(G=old['base_game'],T=old['teacher_game'])
  elif sp=='HIST':
   assert j in p['hist_jobs'] and games==old_arena(seed)[(j['id'],color)]
  else:
   assert j in p['jobs'] and j['split']==sp and set(games)=={'G','T','P'}
  # All occupied own turns, including proof-only trajectories.
  turns={}
  for tag,g in games.items():
   game(g,j['opening'],terminal);turns[tag]={tuple(r['history']):r for r in g['rows'] if r['arm']=='Q'}
   h=[tuple(r['history']) for r in e['roots']+e['zeros'] if tag in r['occ']]
   assert len(h)==len(set(h)) and set(h)==set(turns[tag])
   ct[tag+'_turns']+=len(h)
  assert len({tuple(r['history']) for r in e['roots']+e['zeros']})==len(e['roots'])+len(e['zeros'])
  ng=len(games) if sp in ('TRAIN','TEST') else 0;rg=len(games)-ng
  game_nn=sum(g['nn'] for g in games.values()) if ng else 0
  prefix=cont=reused=0;sums={'G':0,'T':0}
  for r in e['roots']:
   h=r['history'];ss=r['stages'];rd=r['readouts'];occ=r['occ']
   assert r['seed']==seed and r['color']==color and r['family']==json.dumps(j['family'],separators=(',',':'))
   assert rd==stage_reads(ss,seed,ctx);k=initial_stop(rd)
   assert r['choices']['GEOM']==dict(k=k,a=rd[str(k)]['a'],nn=rd[str(k)]['nn'])
   assert r['choices']['FULL_G']==full_teacher(ss,seed,ctx)
   for u,v in zip((0,1,2),(1,2,4)):
    a,b=ss[str(u)],ss[str(v)]
    assert a['history']==b['history']==h and a['physical']<=b['physical'] and a['paths']==b['paths'][:len(a['paths'])] and len(a['paths'])==u and len(b['paths'])==v
   if sp=='RETAINED':
    q=r['old_ref'];assert all(q[x]==e['old_ref'][x] for x in ('file','sha256','line'))
    z=old['roots'][q['root']];assert z['history']==h and z['stages']==ss and z['occ']==occ
    assert set(r['reused'])=={int(a) for a in r['cont'] if a in z['cont']}
    for a in r['reused']:assert r['cont'][str(a)]==z['cont'][str(a)]
   else:
    assert not r['reused'];z=r['prefix'];assert z['history']==h and z['cap']==4 and z['actual_nn']==rd['4']['nn']
    receipt(z,terminal);prefix+=z['actual_nn']
   assert set(r['cont'])=={str(a['a']) for a in rd.values()}
   a0=b0=nr=0
   for a,cs in r['cont'].items():
    assert set(cs)=={'GEOM','FULL_G'}
    for mode,g in cs.items():
     assert g['forced']==int(a) and g['mode']==mode and g['color']==color
     game(g,h+[int(a)],terminal)
     if int(a) in r['reused']:rg+=1;b0+=g['nn']
     else:ng+=1;nr+=1;a0+=g['nn']
   assert a0==r['new_nn'] and b0==r['reused_nn'] and nr==r['new_games']
   cont+=a0;reused+=b0
   for tag in occ:
    v=turns[tag][tuple(h)]
    c=r['choices']['GEOM' if tag=='G' else 'FULL_G'] if tag in ('G','T') else dict(a=rd['1']['a'],k=1,nn=rd['1']['nn'])
    assert (v['played'],v['cap'],v['actual_nn'])==(c['a'],c['k'],c['nn'])
   for tag,mode in [('G','FULL_G'),('T','GEOM')]:
    if tag in occ:
     x,y=r['choices']['FULL_G'],r['choices']['GEOM'];u,v=r['cont'][str(x['a'])][mode],r['cont'][str(y['a'])][mode]
     sums[tag]+=100*(u['payoff']-v['payoff'])-(x['nn']-y['nn']+u['own_nn']-v['own_nn'])
   for mode in ('GEOM','FULL_G'):
    for i,k1 in enumerate((0,1,2)):
     k2=(1,2,4)[i];a=rd[str(k1)];b=rd[str(k2)];u=r['cont'][str(a['a'])][mode];v=r['cont'][str(b['a'])][mode]
     dy=v['payoff']-u['payoff'];dc=b['nn']-a['nn']+v['own_nn']-u['own_nn'];z=diag[f'{mode}/{k1}->{k2}']
     z['rows']+=1;z['same_action']+=int(a['a']==b['a']);z['payoff_gain']+=int(dy>0);z['payoff_loss']+=int(dy<0);z['net_positive']+=int(100*dy-dc>0);z['net100']+=100*dy-dc
     if a['a']==b['a']:assert dy==0 and dc==b['nn']-a['nn']
     if k1>0 and a['prev']!=a['a']:
      v=r['cont'][str(a['prev'])][mode];dy=v['payoff']-u['payoff'];dc=v['own_nn']-u['own_nn'];z=diag[f'{mode}/retain{k1}']
      z['rows']+=1;z['payoff_gain']+=int(dy>0);z['payoff_loss']+=int(dy<0);z['net_positive']+=int(100*dy-dc>0);z['net100']+=100*dy-dc
  for r in e['zeros']:
   for tag in r['occ']:
    v=turns[tag][tuple(r['history'])]
    assert r['move']==v['played'] and (r['kind']=='COMMON_STAGE4' or v['actual_nn']==0)
  g,t=games['G'],games['T'];lhs=100*(t['payoff']-g['payoff'])-(t['own_nn']-g['own_nn'])
  assert lhs==sums['G']==sums['T']==e['telescope']['lhs']==e['telescope']['G']==e['telescope']['T']
  delta['net100']+=lhs;delta['payoff_gain']+=int(t['payoff']>g['payoff']);delta['payoff_loss']+=int(t['payoff']<g['payoff'])
  assert e['counts']['verify_nn']==0
  cc=dict(episodes=1,roots=len(e['roots']),zeros=len(e['zeros']),stages=4*len(e['roots']),new_games=ng,reused_games=rg,prefix_nn=prefix,verify_nn=0,game_nn=game_nn,continuation_nn=cont,reused_nn=reused,physical=prefix+game_nn+cont)
  assert all(e['counts'][k]==v for k,v in cc.items()),(sp,key,cc,e['counts'])
  ct.update(cc)
 assert len(seen)==l['counts']['episodes'] and all(ct[k]==l['counts'][k] for k in ('episodes','roots','zeros','stages','new_games','reused_games','prefix_nn','verify_nn','game_nn','continuation_nn','reused_nn','physical'))
 if sp!='RETAINED':
  js=p['hist_jobs'] if sp=='HIST' else [j for j in p['jobs'] if j['split']==sp]
  assert seen=={(sp,j['id'],s,c) for j in js for s in p['seeds'] for c in (1,-1)}
 else:assert len(seen)==624
 return dict(counts=dict(ct),terminal_replay=dict(terminal),teacher_delta=dict(delta),diagnostics={k:dict(v) for k,v in diag.items()})
def vec(g):
 q=[r for r in g['rows'] if r['arm']=='Q']
 return np.array([1,g['score2']/2,g['own_nn'],len(q),sum(r['cpu_ns'] for r in q)/1e6,sum(r['wall_ns'] for r in q)/1e6,sum(r['wire_bytes'] for r in q),sum(r['request_bytes'] for r in q)])
def stat(a):
 n,y,nn,m,c,w,z,r=map(float,a)
 return dict(games=int(n),score=y/n,own_nn=int(nn),own_moves=int(m),nn_game=nn/n,nn_move=nn/m,cpu_ms_game=c/n,wall_ms_game=w/n,wire_game=z/n,request_game=r/n,total_wire_game=(z+r)/n)
FIELDS=['score_diff','NN_game_saving','NN_move_saving','CPU_saving','wall_saving','response_saving','request_saving','total_wire_saving','priced_utility_diff']
def effect(a,b):
 den=[b[...,2]/b[...,0],b[...,2]/b[...,3],b[...,4]/b[...,0],b[...,5]/b[...,0],b[...,6]/b[...,0],b[...,7]/b[...,0],(b[...,6]+b[...,7])/b[...,0]]
 num=[a[...,2]/a[...,0],a[...,2]/a[...,3],a[...,4]/a[...,0],a[...,5]/a[...,0],a[...,6]/a[...,0],a[...,7]/a[...,0],(a[...,6]+a[...,7])/a[...,0]]
 vals=[np.divide(u,v,out=np.full_like(u,np.nan,dtype=float),where=v>0) for u,v in zip(num,den)]
 ds=a[...,1]/a[...,0]-b[...,1]/b[...,0]
 return np.stack([ds,*[1-x for x in vals],2*ds-.01*(num[0]-den[0])],axis=-1)
def arena(sp,ctx):
 l=read(D/f'{sp}_LOCK.json');p=ctx['plan'];names=l['arms'];m=read(D/'CANDIDATES92.json');model=read(D/'MODEL92.json');fams={};seen=set();ct=C.Counter();stops=C.defaultdict(C.Counter);rescue=C.defaultdict(C.Counter);err=0.
 assert names==(m['cal_arms'] if sp=='CAL' else read(D/'ARENA_SPEC92.json')['arms'])
 for e in stream(sp):
  a=e['COMPACT_GEOM'];j=a['job'];key=(j['id'],a['seed'],a['color'])
  assert set(e)==set(names) and key not in seen and j in p['jobs'] and j['split']==sp;seen.add(key)
  for name,g in e.items():
   assert g['job']==j and (g['seed'],g['color'])==key[1:]
   game(g,j['opening'],ct);fams.setdefault(j['id'],{}).setdefault(name,np.zeros(8));fams[j['id']][name]+=vec(g)
   for r in g['rows']:
    if r['arm']!='Q':continue
    if r['actual_nn']>0:stops[name][str(r['cap'])]+=1
    tt=r.get('seq92',{}).get('trace',r.get('seq92_python',[]))
    if tt:
     rescue[name]['activated']+=sum(x['after'] and not x['before'] for x in tt)
     rescue[name]['retained']+=int(tt[-1]['move']!=tt[-1]['base'])
     rescue[name]['active_stop1']+=int(tt[-1]['after'] and tt[-1]['k']==1);rescue[name]['active_stop2']+=int(tt[-1]['after'] and tt[-1]['k']==2);rescue[name]['active_stop4']+=int(tt[-1]['after'] and tt[-1]['k']==4)
     if 'seq92' in r:
      rescue[name]['fallback']+=sum(not x['native'] for x in tt);rescue[name]['native']+=sum(x['native'] for x in tt)
    if name in m['candidates'] and 'prefix87' in r:
     st=dict(active=False,prev=None);ss=r['prefix87']['trace']
     assert len(ss)==len(tt)
     for s,x in zip(ss,tt):
      go,mv,z=callback(m['candidates'][name],s,g['seed'],ctx,st)
      for k in ('k','base','basego','prev','before','after','go','move'):assert z[k]==x[k],(name,k)
      for k in ('gain','retain_gain','teacher_gain'):assert abs(z[k]-x[k])<1e-12
      ct['replayed_decisions']+=1
  pairs=[(m['native_arm'],'NATIVE_SEQ','COMPACT_SEQ')]
  if sp=='ARENA':pairs.append((model['selected'],'NATIVE_SELECTED','COMPACT_SELECTED'))
  for aa,bb,cc in pairs:
   a,b,c=(e[x] for x in (aa,bb,cc));assert all(a[k]==b[k]==c[k] for k in ('history','payoff','score2','nn','own_nn'))
   for x,y,z in zip(a['rows'],b['rows'],c['rows']):
    assert all(x[k]==y[k]==z[k] for k in ('history','played','cap','actual_nn','cache_receipt'))
    if x['arm']=='Q':
     n,f,v,act,ret=compare(x,y,z);err=max(err,v);ct['parity_stages']+=n;ct['parity_fallbacks']+=f
   ct['parity_'+aa]+=1
  ct['episodes']+=1
 assert seen=={(j['id'],s,c) for j in p['jobs'] if j['split']==sp for s in p['seeds'] for c in (1,-1)}
 assert ct['episodes']==l['counts']['episodes'] and ct['games']==l['counts']['games'] and ct['move_receipts']==l['counts']['moves'] and ct['move_physical']==l['counts']['physical']
 ids=sorted(fams);a=np.array([[fams[f][k] for k in names] for f in ids]);tot=a.sum(axis=0);rng=np.random.default_rng(p['bootstrap_seed']);ix=rng.integers(len(ids),size=(p['bootstrap_reps'],len(ids)));boot=a[ix].sum(axis=1)
 w=rng.exponential(size=(p['bootstrap_reps'],len(ids)));w/=w.sum(axis=1,keepdims=True);bb=np.einsum('rf,fak->rak',w,a)
 pairs=[(x,'COMPACT_GEOM') for x in names if x!='COMPACT_GEOM']+[(m['native_arm'],'COMPACT_T'),('COMPACT_SEQ',m['native_arm']),('COMPACT_SEQ','NATIVE_SEQ'),('COMPACT_GEOM','KX5'),(model['selected'],'COMPACT_T')]
 if sp=='ARENA':pairs += [('COMPACT_SELECTED',model['selected']),('COMPACT_SELECTED','NATIVE_SELECTED'),('COMPACT_SELECTED','KX5')]
 out={}
 for x,y in pairs:
  i,j=names.index(x),names.index(y);d=effect(tot[i],tot[j]);s=effect(boot[:,i],boot[:,j]);b=effect(bb[:,i],bb[:,j]);lo,hi=np.nanquantile(s,[.025,.975],axis=0)
  clean=lambda a:[float(x) if np.isfinite(x) else None for x in a]
  out[x+'_vs_'+y]=dict(point=clean(d),lo=clean(lo),hi=clean(hi),undefined_bootstrap=np.isnan(s).sum(axis=0).tolist(),prob_positive_net=float(np.mean(b[:,8]>0)),prob_joint=float(np.mean((b[:,0]>=-.05)&(b[:,2]>=.30))))
 return dict(counts=dict(ct),families=len(ids),stats={k:stat(tot[i]) for i,k in enumerate(names)},stops={k:dict(v) for k,v in stops.items()},rescue={k:dict(v) for k,v in rescue.items()},max_gain_error=err,comparisons=out,fields=FIELDS)
def main():
 ctx=setup();p=ctx['plan'];prior=set()
 for f,h in p['prior_locks'].items():
  assert sha(ROOT/f)==h
  for j in read(ROOT/f).get('jobs',[]):
   v=j.get('opening') if isinstance(j,dict) else None
   if isinstance(v,list) and len(v)==4 and all(type(a)==int and 0<=a<49 for a in v):prior.add(family(v))
 fresh=[family(j['opening']) for j in p['jobs']];assert len(fresh)==len(set(fresh))==104 and not set(fresh)&prior and len(prior)==p['prior_families']
 for name,commit in [('CANDIDATES92.json','d02dd180e73561c29cf09cd8ca7b3a2bfadcfe5e'),('MODEL92.json','1138f03b0d55442a76c70a2e4c122226b485e965'),('ARENA_SPEC92.json','1138f03b0d55442a76c70a2e4c122226b485e965')]:
  assert git('show',commit+':'+str((D/name).relative_to(ROOT)))==(D/name).read_bytes()
 z=dict(overlap=dict(prior=len(prior),fresh=len(fresh),overlap=0),datasets={},arenas={})
 for s in ('RETAINED','HIST','TRAIN','TEST'):
  z['datasets'][s]=dataset(s,ctx);print(s,z['datasets'][s]['counts'],z['datasets'][s]['teacher_delta'],flush=True)
 model=read(D/'MODEL92.json');m=read(D/'CANDIDATES92.json');rs,meta=load('TEST',ctx)
 z['test_surrogate']={a:{mode:estimate(g,rs,meta,mode) for mode in ('GEOM','FULL_G')} for a,g in m['candidates'].items()}
 h=[r for sp in ('RETAINED','HIST','TRAIN') for r in load(sp,ctx)[0]]
 f=fit(h,m['candidates'][model['selected']]['spec'])
 assert f['buy']==m['candidates'][model['selected']]['buy'] and f['retain']==m['candidates'][model['selected']]['retain']
 z['refit']=dict(arm=model['selected'],buy_retain_exact=True,roots=len(h))
 for s in ('CAL','ARENA'):
  z['arenas'][s]=arena(s,ctx);print(s,z['arenas'][s]['counts'],z['arenas'][s]['rescue'],flush=True)
 z['sources']={f:sha(D/f) for f in ('PLAN92.json','CANDIDATES92.json','MODEL92.json','ARENA_SPEC92.json','collect92.py','arena92.py','arena92_final.py','policy92.py','fit92.py','common92.py','bridge92.py','select92.py','audit92.py')}
 (D/'AUDIT92.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print('AUDIT92 PASS',z['overlap'],z['refit'],flush=True)
if __name__=='__main__':main()
