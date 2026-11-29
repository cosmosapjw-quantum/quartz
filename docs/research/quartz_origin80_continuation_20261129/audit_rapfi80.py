"""Independent scalar audit for k36 common-proof locked/unlocked/adaptive horizon experiment."""
from plan80 import D,T,ROOT,read,sha
import sys,gzip,json,collections as C,random,statistics,subprocess
sys.path.insert(0,str(D.parent/'quartz_kinetic58_stop_20261128'))
import audit58 as a
from rapfi80 import e
def leader(v):
 i=max(range(len(v)),key=lambda i:(v[i][1],i));return v[i][0],min((v[i][1]-n+int(j<i) for j,(m,n) in enumerate(v) if j!=i),default=None)
def request(h,r,arm,table=None):
 q=arm!='B128';cap=r['selected_cap'];x=r['native'];assert x['history']==h and x['locked']==q
 assert r['move']==x['best'] and r['nn']==x['NN_calls'] and r['visits']==x['visits']
 for k in ('nn','cpu_ns','wall_ns'):assert type(r[k]) is int and r[k]>=0
 if arm=='AD':
  assert table is not None and x['horizons']==table and x['requested_cap'] is None
  assert cap==(128 if r['kind']=='CERTIFICATE' else table[x['bin']])
  initial=256
 else:
  assert x['requested_cap']==cap==int(arm[1:]) and x['horizons'] is None;initial=cap
 a.vote(h,15,r,q,cap)
 if r['kind']=='CERTIFICATE':assert r['nn']==0;return
 p=x['prefix_votes'];v0=x['probe_votes'];v=x['votes'];assert [m for m,n in p]==[m for m,n in v0]==[m for m,n in v]
 n=sum(n for m,n in p);nn=x['prefix_nn'];d=leader(p)[1];probe=x['probe_wave'];assert 0<probe<=len(x['waves'])
 b,d0=leader(v0);bin0=int(b!=v0[0][0])+2*int(b!=leader(p)[0])+4*int(d0 is None or d0>=8)
 assert x['bin']==bin0
 for i,w in enumerate(x['waves']):
  bn,bnn,bd,an,ann,ad,target,vcap=w;assert (bn,bnn,bd)==(n,nn,d)
  hcap=initial if i<probe else cap
  if i<probe:assert n<32 and nn<32
  assert target==hcap-nn and vcap==min(8,hcap-n) and 0<=ann-nn<=target and 0<=an-n<=vcap
  if q:assert d is not None and d>0 and d<=hcap-n
  n,nn,d=an,ann,ad
  if i+1==probe:assert n==sum(k for m,k in v0) and nn==x['probe_nn'] and d==d0 and (n>=32 or nn>=32) and n<=39
  a.CT['waves']+=1
 assert (n,nn,d)==(r['visits'],r['nn'],leader(v)[1]);a.CT['wave_receipts']+=1
def cont(z,h,m):
 _,actor,w=e.replay(h,'freestyle');assert w is None and z['actor']==actor and z['forced']==m
 hh=h+[m]
 for r in z['rows']:
  _,side,w=e.replay(hh,'freestyle');assert w is None and r['player']==side and r['arm']==('Q96' if side==actor else 'B128')
  request(hh,r,r['arm']);hh.append(r['move'])
 _,_,w=e.replay(hh,'freestyle');assert w is not None and w==z['winner'] and hh==z['history'] and z['payoff']==actor*w and z['nn']==sum(r['nn'] for r in z['rows'])
def data(sp,p):
 l=read(D/f'RAPFI_{sp}_LOCK.json');assert l['plan']==sha(D/'RAPFI_PLAN80.json') and l['source']==sha(D/'rapfi80.py')
 seen=set();ct=C.Counter();rs=[]
 for f in l['files']:
  assert sha(D/f['file'])==f['sha256'];part=C.Counter()
  with gzip.open(D/f['file'],'rt') as ff:
   for line in ff:
    r=json.loads(line);j=r['job'];assert j in p['jobs'] and j['split']==sp and j['id'] not in seen;seen.add(j['id'])
    h=j['opening'].copy();last=None
    for z in r['screen']:
     assert z['history']==h;request(h,z['q'],'Q96');last=z['q']
     if 'b' in z:
      assert last['kind']=='CERTIFICATE';request(h,z['b'],'B128');h.append(z['b']['move'])
    assert h==r['history'] and r['eligible']==(last is not None and last['kind']!='CERTIFICATE')
    part['screened']+=1;part['eligible']+=r['eligible'];part['screen_nn']+=sum(x['q']['nn']+x.get('b',{}).get('nn',0) for x in r['screen'])
    if not r['eligible']:continue
    assert r['Q96']==last
    request(h,r['Q128'],'Q128');v,u=r['Q96'],r['Q128'];assert v['native']['bin']==u['native']['bin']==r['bin']
    for k in ('probe_votes','prefix_votes','probe_nn','prefix_nn'):assert v['native'][k]==u['native'][k]
    cs=r['continuations'];assert set(cs)=={str(v['move']),str(u['move'])}
    for m,z in cs.items():cont(z,h,int(m))
    assert r['gain']==cs[str(u['move'])]['payoff']-cs[str(v['move'])]['payoff'] and r['extra']==max(0,u['nn']-v['nn']) and r['changed']==(v['move']!=u['move'])
    part['additional_root_nn']+=u['nn'];part['continuations']+=len(cs);part['continuation_nn']+=sum(x['nn'] for x in cs.values());part['continuation_moves']+=sum(len(x['rows']) for x in cs.values());rs.append(r)
  assert dict(part)==f['counts'];ct.update(part)
 assert dict(ct)==l['counts'] and seen=={j['id'] for j in p['jobs'] if j['split']==sp}
 print('RAPFI_ROOT_AUDIT',sp,dict(ct),flush=True);return rs
def game(g,j,arm,color,table):
 assert g['job']==j and g['policy']==arm and g['color']==color
 h=j['opening'].copy();c=C.Counter()
 for r in g['rows']:
  _,side,w=e.replay(h,'freestyle');assert w is None and r['player']==side and r['arm']==('Q' if side==color else 'B')
  request(h,r,arm if side==color else 'B128',table)
  tag=r['arm'];c[tag+'moves']+=1
  for k in ('nn','cpu_ns','wall_ns'):c[tag+k]+=r[k]
  h.append(r['move'])
 _,_,w=e.replay(h,'freestyle');assert w is not None and h==g['history'] and w==g['winner'] and g['score2']==1+color*w and g['nn']==c['Qnn']+c['Bnn']
 c.update(games=1,score2=g['score2'],wins=int(g['score2']==2),draws=int(g['score2']==1),losses=int(g['score2']==0),moves=len(g['rows']))
 return c
def main():
 p=read(D/'RAPFI_PLAN80.json');m=read(D/'RAPFI_MODEL80.json');table=m['table']
 assert m['plan']==sha(D/'RAPFI_PLAN80.json') and m['source']==sha(D/'rapfi80.py')
 for sp in ('TRAIN','CAL'):assert m[sp.lower()+'_lock']==sha(D/f'RAPFI_{sp}_LOCK.json')
 assert sha(p['binary'])==p['binary_sha256'] and sha(p['bridge'])==p['bridge_sha256']
 for f in p['assets']:assert sha(f['path'])==f['sha256']
 tr,ca=data('TRAIN',p),data('CAL',p)
 g=sum(r['gain'] for r in tr)/len(tr);c=sum(r['extra'] for r in tr)/len(tr);k=p['shrinkage'];bins=[]
 for i in range(8):
  q=[r for r in tr if r['bin']==i];bins.append(dict(n=len(q),gain=(sum(r['gain'] for r in q)+k*g)/(len(q)+k),cost=(sum(r['extra'] for r in q)+k*c)/(len(q)+k)))
 assert bins==m['bins']
 assert table==[128 if m['price'] is not None and z['gain']-m['price']*z['cost']>0 else 96 for z in bins]
 prefix=str(D.relative_to(ROOT));commit='b5c32b7295a4a79e02275ce6150cda8c180a56a7'
 assert subprocess.check_output(['git','show',commit+':'+prefix+'/RAPFI_MODEL80.json'])==(D/'RAPFI_MODEL80.json').read_bytes()
 fs=subprocess.check_output(['git','ls-tree','-r','--name-only',commit,prefix],text=True).splitlines();assert not any('/RAPFI_ARENA_' in x for x in fs)
 l=read(D/'RAPFI_ARENA_LOCK.json');assert l['plan']==m['plan'] and l['source']==m['source'] and l['model']==sha(D/'RAPFI_MODEL80.json')
 js={j['id']:j for j in p['jobs'] if j['split']=='ARENA'};arms=('Q96','Q128','AD');fam={i:{k:C.Counter() for k in arms} for i in js};ct=C.Counter();seen=set();diff=C.Counter()
 for f in l['files']:
  assert sha(D/f['file'])==f['sha256'];part=C.Counter()
  with gzip.open(D/f['file'],'rt') as ff:
   for line in ff:
    ep=json.loads(line);assert set(ep)==set(arms);j=js[ep['Q96']['job']['id']];color=ep['Q96']['color'];key=(j['id'],color);assert key not in seen;seen.add(key)
    for arm,g in ep.items():
     c=game(g,j,arm,color,table);fam[j['id']][arm].update(c);part['games']+=1;part['moves']+=c['moves'];part['nn']+=c['Qnn']+c['Bnn']
    for arm in ('Q128','AD'):
     diff[arm+'_history']+=ep[arm]['history']!=ep['Q96']['history'];diff[arm+'_score']+=ep[arm]['score2']!=ep['Q96']['score2'];diff[arm+'_nn']+=ep[arm]['nn']!=ep['Q96']['nn']
    part['episodes']+=1
  assert dict(part)==f['counts'];ct.update(part)
 assert dict(ct)==l['counts'] and seen=={(i,c) for i in js for c in (-1,1)}
 def agg(ix):
  out={k:C.Counter() for k in arms}
  for i in ix:
   for k in arms:out[k].update(fam[i][k])
  return out
 def metric(c):return dict(score=c['score2']/(2*c['games']),q_nn_move=c['Qnn']/c['Qmoves'],b_nn_move=c['Bnn']/c['Bmoves'],q_nn_game=c['Qnn']/c['games'],q_cpu_ms_game=c['Qcpu_ns']/c['games']/1e6,q_wall_ms_game=c['Qwall_ns']/c['games']/1e6)
 a0=agg(list(js));metrics={k:metric(v) for k,v in a0.items()};rng=random.Random(p['bootstrap_seed']);ds=[]
 for _ in range(p['bootstrap_reps']):
  z={k:metric(v) for k,v in agg(rng.choices(list(js),k=len(js))).items()};ds.append(z['Q96']['score']-z['Q128']['score'])
 out=dict(counts=dict(ct),arms={k:dict(v) for k,v in a0.items()},metrics=metrics,paired_score_delta=metrics['Q96']['score']-metrics['Q128']['score'],paired_ci95=[sorted(ds)[99],sorted(ds)[3899]],differences=dict(diff),proof=dict(a.CT),model_table=table,prearena_lock_commit=commit,scope='same Rapfi k36 common proof, separate from previous hybrid')
 (D/'RAPFI_SUMMARY80.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('RAPFI_AUDIT_PASS',json.dumps(out),flush=True)
if __name__=='__main__':main()
