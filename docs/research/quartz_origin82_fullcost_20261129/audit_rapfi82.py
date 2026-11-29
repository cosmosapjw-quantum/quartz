"""Separate Rapfi fixed-cap pilot: proof/visit audit, same evaluator on both sides."""
from paths82 import D,T,sha,read
import sys,json,gzip,collections as C,random
sys.path.insert(0,str(D.parent/'quartz_kinetic58_stop_20261128'))
import audit58 as a
def game(g,j,arm,color):
 assert g['job']==j and g['policy']==arm and g['color']==color
 h=j['opening'].copy();c=C.Counter()
 for r in g['rows']:
  side=1-2*(len(h)%2);q=side==color;aa,bb=a.v.orient(h,15);bd,g0=a.v.base(aa,bb,15)
  assert r['move'] in bd and r['player']==side and r['ply']==len(h) and r['arm']==('Q' if q else 'B')
  z=r.get('partial');assert bool(z)==bool(q and g0 is None)
  cap=96 if q else 128
  assert 'target' not in r or (q and arm in ('TARGET','RETAIN'))
  original=r
  if 'retention82' in r:
   assert arm=='RETAIN' and q and 'target' in r
   t=r['target'];g0=r['retention82'];margin=t['values'][1]-t['values'][0] if t['rival'] is not None else 0.
   use=t['chosen']!=t['incumbent'] and margin>.1
   assert g0==dict(proposed=t['chosen'],margin=margin,accepted=use)
   assert r['move']==(t['chosen'] if use else t['incumbent'])
   c['retention_events']+=1;c['retention_accept']+=use
   r=dict(r,move=t['chosen'])
  elif arm=='RETAIN' and q and 'target' in r:raise AssertionError('missing retention gate')
  if z:
   bds=a.replay_proof(h,15,z)
   if z['cert'] is not None:
    assert r['kind']=='PARTIAL47' and r['move']==z['cert'] and r['original_move'] is None and not r['replacement']
    a.vote(h,15,r,True,cap)
   else:
    if 'target' in r:r=a.rapfi_target(h,r,bds)
    a.vote(h,15,r,True,cap,r['original_move'])
    mv=a.v.changed(r['original_move'],r['votes'],bds,15);assert mv==r['move'] and r['replacement']==(mv!=r['original_move'])
  else:a.vote(h,15,r,q,cap)
  a.wave_audit(r,96,q)
  r=original
  if 'target' in r:
   c['target_events']+=1;c['target_extra']+=r['target']['extra_nn'];c['target_compared']+=r['target']['rival'] is not None;c['target_switch']+=r['target']['chosen']!=r['target']['incumbent']
  tag='Q' if q else 'B'
  for k in ('nn','cpu_ns','wall_ns'):assert type(r[k]) is int and r[k]>=0;c[tag+k]+=r[k]
  c[tag+'moves']+=1;c['moves']+=1;h.append(r['move'])
 aa,bb,w=a.v.replay(h,15);assert h==g['history'] and (w or aa|bb==a.v.G[15][1]) and w==g['winner']
 assert g['score2']==1+color*w and g['nn']==c['Qnn']+c['Bnn']
 c.update(games=1,score2=g['score2'],wins=int(g['score2']==2),draws=int(g['score2']==1),losses=int(g['score2']==0))
 return c
def main():
 p=read(D/'RAPFI_PLAN82.json');l=read(D/'RAPFI_LOCK82.json')
 assert sha(p['binary'])==p['binary_sha256'] and sha(p['bridge'])==p['bridge_sha256'] and l['source']==sha(D/'rapfi82.py') and l['plan']==sha(D/'RAPFI_PLAN82.json')
 for x in p['assets']:assert sha(x['path'])==x['sha256']
 ids={j['id']:j for j in p['jobs']};seen=set();arms=('Q96','TARGET','RETAIN');fam={i:{k:C.Counter() for k in arms} for i in ids};total=C.Counter()
 for f in l['files']:
  assert sha(D/f['file'])==f['sha256'];ct=C.Counter()
  for line in gzip.open(D/f['file'],'rt'):
   gs=json.loads(line);assert set(gs)==set(arms);e=gs['Q96'];j=ids[e['job']['id']];color=e['color'];key=(j['id'],color);assert key not in seen;seen.add(key)
   for arm,g in gs.items():
    c=game(g,j,arm,color);fam[j['id']][arm].update(c);ct['games']+=1;ct['moves']+=c['moves'];ct['nn']+=c['Qnn']+c['Bnn']
    for k in ('target_events','target_extra','target_compared','target_switch','retention_events','retention_accept'):
     if k in c:ct[k]+=c[k]
   ct['episodes']+=1
  assert dict(ct)==f['counts'];total.update(ct)
 assert dict(total)==l['counts'] and seen=={(i,c) for i in ids for c in (-1,1)}
 def aggregate(ix):
  out={k:C.Counter() for k in arms}
  for i in ix:
   for k in arms:out[k].update(fam[i][k])
  return out
 def stat(c):
  return dict(score=c['score2']/(2*c['games']),q_nn_move=c['Qnn']/c['Qmoves'],b_nn_move=c['Bnn']/c['Bmoves'],q_nn_game=c['Qnn']/c['games'],q_cpu_ms_game=c['Qcpu_ns']/c['games']/1e6,q_wall_ms_game=c['Qwall_ns']/c['games']/1e6,within_game_call_ratio=(c['Qnn']/c['Qmoves'])/(c['Bnn']/c['Bmoves']))
 a0=aggregate(list(ids));s={k:stat(v) for k,v in a0.items()};rng=random.Random(202611298205);d={k:[] for k in ('TARGET','RETAIN')}
 for _ in range(4000):
  t={k:stat(v) for k,v in aggregate(rng.choices(list(ids),k=len(ids))).items()}
  for k in d:d[k].append(t[k]['score']-t['Q96']['score'])
 out=dict(counts=dict(total),arms={k:dict(c) for k,c in a0.items()},metrics=s,paired={k:dict(delta=s[k]['score']-s['Q96']['score'],ci95=[sorted(v)[99],sorted(v)[3899]]) for k,v in d.items()},proof=dict(a.CT),scope='16 fresh families; same Rapfi B128 opponent separately; targeted 5-visit probes vs Q96, not adaptive Bayesian transfer',lock_sha256=sha(D/'RAPFI_LOCK82.json'))
 (D/'RAPFI_SUMMARY82.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(out,indent=2,sort_keys=True),flush=True)
if __name__=='__main__':main()
