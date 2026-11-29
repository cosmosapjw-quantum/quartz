"""Independent proof/budget, action-label, gate and game audit of Rapfi."""
from paths83 import D,ROOT,T,sha,read
from data83 import raw
import sys,collections as C,random,json,math,subprocess
sys.path.insert(0,str(D.parent/'quartz_kinetic58_stop_20261128'))
import audit58 as a
from rapfi83 import features,predict_gate
from policy83 import fit
PRICE=.002
def row(r,h,color,mode,m):
 side=1-2*(len(h)%2);q=side==color;aa,bb=a.v.orient(h,15);bd,g0=a.v.base(aa,bb,15)
 assert r['move'] in bd and r['player']==side and r['ply']==len(h) and r['role']==('Q' if q else 'B')
 z=r.get('partial');assert bool(z)==bool(q and g0 is None);cap=96 if q else 128
 t=r.get('target');c=C.Counter()
 assert not t or (q and mode in ('SCREEN','TARGET','MEAN','RISK'))
 original=r
 if 'gate83' in r:
  assert q and mode in ('MEAN','RISK') and t and t['rival'] is not None
  f=features(h,r);g=r['gate83'];mod=m['model'];x=f
  mu=[sum(t*M[k] for t,M in zip(x,mod['M']))*mod['scale'][k] for k in (0,1)]
  k0=sum(x[i]*mod['P'][i][j]*x[j] for i in range(len(x)) for j in range(len(x)))
  v=[1,-PRICE*8*mod['scale'][1]];var=max(0.,k0*sum(v[i]*mod['Sigma'][i][j]*v[j] for i in (0,1) for j in (0,1)))
  use=mu[0]-PRICE*8*mu[1]-(math.sqrt(var) if mode=='RISK' else 0)>0
  assert use==predict_gate(mod,f,mode)==g['accepted'] and g['mode']==mode and g['features']==f
  assert r['move']==g['proposed']==(t['rival'] if use else t['incumbent'])
  c['gate_accept']+=use;r=dict(r,move=t['chosen'])
 elif q and t and mode in ('MEAN','RISK'):assert t['rival'] is None
 if z:
  bds=a.replay_proof(h,15,z)
  if z['cert'] is not None:
   assert r['kind']=='PARTIAL47' and r['move']==z['cert'] and r['original_move'] is None and not r['replacement'];a.vote(h,15,r,True,cap)
  else:
   if t:r=a.rapfi_target(h,r,bds)
   a.vote(h,15,r,True,cap,r['original_move'])
   mv=a.v.changed(r['original_move'],r['votes'],bds,15);assert mv==r['move'] and r['replacement']==(mv!=r['original_move'])
 else:a.vote(h,15,r,q,cap)
 a.wave_audit(r,96,q)
 r=original
 if t:c['target_events']+=1;c['target_extra']+=t['extra_nn']
 tag='Q' if q else 'B'
 for k in ('nn','cpu_ns','wall_ns'):assert type(r[k]) is int and r[k]>=0;c[tag+k]+=r[k]
 c[tag+'moves']+=1;c['moves']+=1
 return c
def terminal(g,h,color,mode,m):
 c=C.Counter()
 for r in g['rows']:
  c.update(row(r,h,color,mode,m));h=h+[r['move']]
 aa,bb,w=a.v.replay(h,15);assert h==g['history'] and (w or aa|bb==a.v.G[15][1]) and w==g['winner']
 assert g['nn']==c['Qnn']+c['Bnn'];c['score2']=1+color*w
 return c
def main():
 p=read(D/'RAPFI_PLAN83.json');m=read(D/'RAPFI_MODEL83.json')
 assert sha(p['binary'])==p['binary_sha256'] and sha(p['bridge'])==p['bridge_sha256']
 for x in p['assets']:assert sha(x['path'])==x['sha256']
 assert len(set(j['family'] for j in p['jobs']))==len(p['jobs'])
 for j in p['jobs']:
  from experiment import family
  assert j['family']==family(j['opening'])
 for f in p['prior_locks']:assert sha(ROOT/f['path'])==f['sha256']
 seen=set();totals={};pairs={}
 for sp in ('TRAIN','CAL'):
  l=read(D/f'RAPFI_{sp}_LOCK.json');assert l['plan']==sha(D/'RAPFI_PLAN83.json') and l['source']==sha(D/'rapfi83.py') and m[sp.lower()+'_lock']==sha(D/f'RAPFI_{sp}_LOCK.json')
  total=C.Counter();pairs[sp]=[]
  for f in l['files']:
   assert sha(D/f['file'])==f['sha256'];ct=C.Counter()
   for x in raw(D/f['file']):
    j=x['job'];color=x['color'];key=(j['id'],color);assert j in p['jobs'] and j['split']==sp and key not in seen and color in (-1,1);seen.add(key)
    h=j['opening'].copy();pair=x['pair'];found=False
    for i,r in enumerate(x['screen']):
     assert len(h)<=p['scan_max'];row(r,h,color,'SCREEN',m);ct['screen_nn']+=r['nn'];ct['screen_moves']+=1
     t=r.get('target')
     if t and t['rival'] is not None:
      assert i==len(x['screen'])-1 and pair and h==pair['history'];found=True;break
     h.append(t['incumbent'] if t else r['move'])
    assert h==x['history'] and found==bool(pair)
    if pair:
     t=r['target'];low=pair['low'];row(low,h,color,'Q96',m)
     assert low['move']==t['incumbent'] and low['nn']==r['root_nn'] and low['votes']==r['votes'] and pair['extra']==t['extra_nn']
     assert pair['features']==features(h,r);cc=[]
     for kind,k in [('incumbent','incumbent'),('challenger','rival')]:
      g=pair[kind];assert g['forced']==t[k];v=terminal(g,h+[g['forced']],color,'Q96',m)
      assert g['payoff']==color*g['winner'] and g['actor_nn']==v['Qnn'];cc.append(v)
      ct['continuations']+=1;ct['continuation_nn']+=g['nn'];ct['continuation_moves']+=len(g['rows'])
     assert pair['delta']==[cc[1]['score2']-cc[0]['score2'],cc[1]['Qnn']-cc[0]['Qnn']]
     ct['pairs']+=1;ct['control_nn']+=low['nn'];pairs[sp].append((j['id'],pair))
    ct['episodes']+=1
   assert dict(ct)==f['counts'];total.update(ct)
  assert dict(total)==l['counts'];totals[sp]=dict(total);print(sp,'AUDIT',dict(total),flush=True)
 tr=pairs['TRAIN'];ct=C.Counter(i for i,z in tr)
 model=fit([(z['features'],[z['delta'][0],z['delta'][1]/8],1/ct[i]) for i,z in tr],['RAPFI'])
 assert model==m['model']
 def metrics(rs,mode):
  rr=[]
  for i,z in rs:
   use=mode!='Q96' and predict_gate(model,z['features'],mode);d,f=z['delta'] if use else (0,0);c=z['extra'] if mode!='Q96' else 0;rr.append((d,f,c,d-PRICE*(f+c),use))
  n=len(rr);return dict(n=n,d=sum(x[0] for x in rr)/n,f=sum(x[1] for x in rr)/n,root=sum(x[2] for x in rr)/n,net=sum(x[3] for x in rr)/n,accept=sum(x[4] for x in rr))
 for sp in ('TRAIN','CAL'):
  assert {k:metrics(pairs[sp],k) for k in ('Q96','MEAN','RISK')}==m[sp.lower()]
 valid=[k for k in ('MEAN','RISK') if m['cal'][k]['d']>=0 and m['cal'][k]['net']>0];assert m['selected']==(max(valid,key=lambda k:m['cal'][k]['net']) if valid else 'Q96')
 commit='35bae974754cbff45425483f3573d8a5c2cb53ad'
 assert subprocess.check_output(['git','show',commit+':'+str(D.relative_to(ROOT))+'/RAPFI_MODEL83.json'])==(D/'RAPFI_MODEL83.json').read_bytes()
 l=read(D/'RAPFI_ARENA_LOCK.json');assert l['model']==sha(D/'RAPFI_MODEL83.json') and l['source']==sha(D/'rapfi83.py') and l['plan']==sha(D/'RAPFI_PLAN83.json')
 arms=('Q96','TARGET','BAYES','SELECT');fam={j['id']:{k:C.Counter() for k in arms} for j in p['jobs'] if j['split']=='ARENA'};total=C.Counter()
 for f in l['files']:
  assert sha(D/f['file'])==f['sha256'];ct=C.Counter()
  for ep in raw(D/f['file']):
   assert set(ep)==set(arms);j=ep['Q96']['job'];color=ep['Q96']['color'];key=(j['id'],color);assert j in p['jobs'] and j['split']=='ARENA' and key not in seen;seen.add(key)
   for k,g in ep.items():
    mode=m['selected'] if k=='SELECT' else 'MEAN' if k=='BAYES' else k
    assert g['mode']==mode and g['policy']==k and g['job']==j and g['color']==color
    c=terminal(g,j['opening'].copy(),color,mode,m);assert g['score2']==c['score2']
    c['games']=1;fam[j['id']][k].update(c)
    ct['games']+=1;ct['moves']+=c['moves'];ct['nn']+=g['nn'];ct['target_events']+=c['target_events'];ct['gate_accept']+=c['gate_accept']
   if m['selected']=='Q96':assert all(ep['Q96'][k]==ep['SELECT'][k] for k in ('history','score2','nn'))
   ct['episodes']+=1
  assert dict(ct)==f['counts'];total.update(ct)
 assert dict(total)==l['counts'] and seen=={(j['id'],c) for j in p['jobs'] for c in (-1,1)}
 def agg(ix):
  out={k:C.Counter() for k in arms}
  for i in ix:
   for k in arms:out[k].update(fam[i][k])
  return out
 def stat(c):return dict(score=c['score2']/(2*c['games']),q_nn_move=c['Qnn']/c['Qmoves'],q_nn_game=c['Qnn']/c['games'],q_cpu_ms_game=c['Qcpu_ns']/c['games']/1e6,nn_ratio_to_opponent=(c['Qnn']/c['Qmoves'])/(c['Bnn']/c['Bmoves']))
 ids=list(fam);c0=agg(ids);s={k:stat(v) for k,v in c0.items()};rng=random.Random(202611298305);ds={k:[] for k in arms[1:]}
 for i in range(4000):
  q={k:stat(v) for k,v in agg(rng.choices(ids,k=len(ids))).items()}
  for k in ds:ds[k].append(q[k]['score']-q['Q96']['score'])
 out=dict(counts=totals,arena_counts=dict(total),arms={k:dict(v) for k,v in c0.items()},metrics=s,paired={k:dict(delta=s[k]['score']-s['Q96']['score'],ci95=[sorted(v)[99],sorted(v)[3899]]) for k,v in ds.items()},proof=dict(a.CT),fit_replay=True,prearena_commit=commit)
 (D/'RAPFI_SUMMARY83.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('RAPFI_AUDIT_PASS',json.dumps(out),flush=True)
if __name__=='__main__':main()
