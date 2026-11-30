"""Independent line replay, actual receipt audit and family-balanced evidence."""
from paths95 import *
from data95 import lines
from live95 import load,rap_gate
import weights95 as mh
import collections as C,statistics,math,gzip
def add(board,h,a,n,k):
 assert type(a)==int and 0<=a<n*n and board[a]==0
 p=1-2*(len(h)%2);board[a]=p;h.append(a);y,x=divmod(a,n)
 for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
  cnt=1
  for s in (-1,1):
   yy,xx=y+s*dy,x+s*dx
   while 0<=yy<n and 0<=xx<n and board[n*yy+xx]==p:
    cnt+=1;yy+=s*dy;xx+=s*dx
  if cnt>=k:return p
 return 0 if len(h)==n*n else None
def replay_open(opening,n,k):
 b=[0]*(n*n);h=[];w=None
 for a in opening:
  assert w is None;w=add(b,h,a,n,k)
 return b,h,w
def verify_game(g,lane,m,ct):
 n,k=(7,4) if lane=='NN' else (15,5);base='B32' if lane=='NN' else 'B128';color=g['color'];assert color in (-1,1)
 b,h,w=replay_open(g['job']['opening'],n,k)
 for r in g['rows']:
  assert w is None and r['history']==h
  side=1-2*(len(h)%2);assert r['side']==side and r['arm']==(g['arm'] if side==color else base)
  assert r['calls']>=0 and r['visits']>=0 and r['cpu_ns']>=0 and r['wall_ns']>=0
  a=r['receipt'];assert a['history']==h
  if lane=='NN':
   assert r['calls']==a['actual_nn']==a['physical_nn'] and r['move']==a.get('played',a['move'])
   assert r['visits']==a['visits'] and r['visits']<=r['cap'] and r['calls']<=r['visits']+1
   z=a['cache_receipt'];keys=[(v[0],v[1],v[2],tuple(v[3])) for v in z['keys']]
   seen=set();hits=[]
   for i,key in enumerate(keys):
    if key in seen:hits.append(i)
    seen.add(key)
   assert len(seen)==r['calls']==z['physical'] and len(keys)==z['logical'] and hits==z['hit_indices']
   ts=r['trace']
   if ts:
    assert ts[-1]['move']==r['move'] and ts[-1]['k']==r['cap'] and ts[-1]['physical']==r['calls'] and not ts[-1]['go']
    assert all(t['go'] for t in ts[:-1]) and all(t['target']==ts[-1]['k'] and t['move'] in t['pool'] for t in ts)
    assert [t['k'] for t in ts]==list((0,1,2,4)[:len(ts)])
    ct['option_traces']+=1
  else:
   assert a['best']==r['move'] and a['NN_calls']==r['calls'] and a['visits']==r['visits'] and a['player']==side and r['request']['history']==h
   assert r['calls']<=a['cap'] and r['visits']<=a['cap']
   if r['probe'] is not None:
    assert r['arm']=='OPTIONS' and r['probe']['buy']==rap_gate(m['rapfi'],r['probe']['prefix'])
    ct['rapfi_probes']+=1;ct['rapfi_buys']+=int(r['probe']['buy'])
  w=add(b,h,r['move'],n,k);ct['moves']+=1;ct['calls']+=r['calls']
 assert w is not None and w==g['winner'] and h==g['history'];ct['games']+=1
def verify_fixed(g,h,a,actor,ct):
 b,hh,w=replay_open(h+[a],7,4)
 for r in g['rows']:
  assert w is None and r['history']==hh and r['player']==1-2*(len(hh)%2)
  assert r['arm']==('Q' if r['player']==actor else 'B')
  w=add(b,hh,r['played'],7,4);ct['moves']+=1;ct['calls']+=r['actual_nn']
 assert w is not None and w==g['winner'] and hh==g['history'] and g['payoff']==actor*w
 assert g['nn']==sum(r['actual_nn'] for r in g['rows']) and g['own_nn']==sum(r['actual_nn'] for r in g['rows'] if r['arm']=='Q')
 ct['games']+=1
def measure(g,color,price):
 r=[r for r in g['rows'] if r['side']==color];c=sum(x['calls'] for x in r);y=g['winner']*color
 return dict(score=(1+y)/2,payoff=y,calls=c,moves=len(r),cpu_ns=sum(x['cpu_ns'] for x in r),wall_ns=sum(x['wall_ns'] for x in r),utility=y-price*c,lat=[x['wall_ns']/1e6 for x in r],routes=dict(C.Counter(x['route'] for x in r)),horizons=dict(C.Counter(str(x['trace'][-1]['target']) for x in r if x.get('trace'))),buys=sum(bool(x.get('probe') and x['probe']['buy']) for x in r))
def agg(rows):
 N=len(rows);n=sum(x['moves'] for x in rows);c=sum(x['calls'] for x in rows);t=sum(x['cpu_ns'] for x in rows);w=sum(x['wall_ns'] for x in rows);lat=sorted(q for r in rows for q in r['lat']);routes=C.Counter();horizons=C.Counter()
 for r in rows:routes.update(r['routes']);horizons.update(r['horizons'])
 return dict(games=N,score=sum(x['score'] for x in rows)/N,W=sum(x['payoff']==1 for x in rows),D=sum(x['payoff']==0 for x in rows),L=sum(x['payoff']==-1 for x in rows),calls=c,calls_game=c/N,calls_move=c/max(1,n),moves=n,cpu_ms_game=t/1e6/N,cpu_ms_move=t/1e6/max(1,n),wall_ms_game=w/1e6/N,p95_ms=lat[math.ceil(.95*len(lat))-1] if lat else None,utility=sum(x['utility'] for x in rows)/N,routes=dict(routes),horizons=dict(horizons),buys=sum(x['buys'] for x in rows))
def main():
 p,m,rp=load();freeze=read(D/'ARENA_FREEZE95.json');l=read(RUN/'ARENA_LOCK.json');assert l['freeze']==sha(D/'ARENA_FREEZE95.json') and l['source']==sha(D/'arena95.py')
 indexes={'NN':{},'RAPFI':{}};ct=C.Counter();diag=[]
 for f in l['files']:
  path=RUN/f['file'];assert sha(path)==f['sha256'];local=C.Counter()
  for g in lines(path):
   lane=f['lane']
   if lane=='DIAG':
    h=g['job']['h'];a0=g['arms']['SAFE_PRIOR0']['move'];a1=g['arms']['COMPACT_GEOM']['move'];assert a0!=a1
    z={}
    for name,a in g['arms'].items():
     assert a['move'] not in h;verify_fixed(a['GEOM'],h,a['move'],g['color'],local);verify_game(a['B32'],'NN',m,local)
     q=a['GEOM'];b=a['B32'];bmeasure=measure(b,g['color'],.01)
     z[name]=dict(move=a['move'],GEOM=dict(payoff=q['payoff'],calls=q['own_nn'],utility=q['payoff']-.01*q['own_nn']),B32={x:bmeasure[x] for x in ('payoff','calls','utility')})
    diag.append(dict(job=g['job'],color=g['color'],arms=z));continue
   verify_game(g,lane,m,local);job=g['job'];assert job==p['nn' if lane=='NN' else 'rapfi'][job['id']]
   key=(job['id'],g.get('seed',0),g['arm'],g['color']);assert key not in indexes[lane];indexes[lane][key]=g
  for k in ('games','calls','moves'):assert local[k]==f['counts'][k],(f['file'],k,local[k],f['counts'][k])
  ct.update(local)
 for k in ('games','calls','moves'):assert ct[k]==l['counts'][k]
 assert len(diag)==12
 result={};familydata={}
 for lane,idx in indexes.items():
  price=.01 if lane=='NN' else .002;base='B32' if lane=='NN' else 'B128';jobs=p['nn' if lane=='NN' else 'rapfi'];seeds=sorted(map(int,p['models'])) if lane=='NN' else [0]
  arms=freeze['nn_arms' if lane=='NN' else 'rapfi_arms'];out={};fd={}
  for arm in [base]+arms:
   rows=[];fam={}
   for j in jobs:
    rr=[]
    for seed in seeds:
     for c in (-1,1):
      g=idx[(j['id'],seed,arm,1 if arm==base else c)];v=measure(g,c,price);rr.append(v);rows.append(v)
    fam[str(j['id'])]=agg(rr)
   out[arm]=agg(rows);fd[arm]=fam
  assert len(idx)==len(jobs)*len(seeds)*(1+2*len(arms))
  b=out[base]
  for a,q in out.items():
   q['call_saving_move']=1-q['calls_move']/b['calls_move'] if b['calls_move'] else None
   q['call_saving_game']=1-q['calls_game']/b['calls_game'] if b['calls_game'] else None
   q['cpu_saving_move']=1-q['cpu_ms_move']/b['cpu_ms_move'] if b['cpu_ms_move'] else None
   q['net_vs_base']=q['utility']-b['utility']
  result[lane]=out;familydata[lane]=fd
 z=dict(lock=sha(RUN/'ARENA_LOCK.json'),counts=dict(ct),results=result,families=familydata,diagnostic=diag,scope='all terminal games; B/B mirror contributes both seats logically but counted once in physical totals; own cost and signed payoff; exact replay, original receipts, not independent optimal-play oracle')
 dump(D/'AUDIT95.json',z)
 for lane,out in result.items():
  print(lane)
  for a,q in out.items():print(a,'score',round(q['score'],5),'calls/move',round(q['calls_move'],5),'calls/game',round(q['calls_game'],5),'CPU ms/move',round(q['cpu_ms_move'],5),'net/base',round(q['net_vs_base'],5),'buys',q['buys'],'horizons',q['horizons'],flush=True)
 for mode in ('GEOM','B32'):
  v=[r['arms']['COMPACT_GEOM'][mode]['utility']-r['arms']['SAFE_PRIOR0'][mode]['utility'] for r in diag]
  print('DISCORD12',mode,statistics.mean(v),sum(x>0 for x in v),sum(x<0 for x in v),sum(x==0 for x in v),flush=True)
 print('AUDIT_OK',dict(ct),flush=True)
 # Update only fresh arena evidence for future mutation; frozen current model unchanged.
 state=read(D/'MATHHARNESS95.json');fit=read(D/'FIT95.json');spec={'OPTIONS':fit['cv'][fit['selected']]['spec'],**{a:fit['cv'][a]['spec'] for a in freeze['nn_arms'] if a in fit['cv']}}
 fs=familydata['NN'];families=sorted(fs['OPTIONS']);credit={}
 for t in mh.TOKENS:
  yes=[a for a,x in spec.items() if t in x.values()];no=[a for a in spec if a not in yes]
  if not yes or not no:continue
  v=[statistics.mean(fs[a][f]['utility'] for a in yes)-statistics.mean(fs[a][f]['utility'] for a in no) for f in families]
  credit[t]=dict(mean=statistics.mean(v),families=len(families),yes=yes,no=no)
 mh.update(state,'C07_fresh_arena:'+z['lock'],credit)
 # Different evaluator cost units: separate policy proposal distribution for Rapfi.
 ff=familydata['RAPFI'];arms=freeze['rapfi_arms'];rcredit={}
 for a in arms:
  d=[ff[a][f]['utility']-statistics.mean(ff[b][f]['utility'] for b in arms if b!=a) for f in ff[a]]
  mu=statistics.mean(d);n=len(d);rcredit[a]=dict(mean=mu,families=n,mass=math.exp(max(-1,min(1,mu*n/(n+8)/.05))))
 tot=sum(v['mass'] for v in rcredit.values())
 for v in rcredit.values():v['probability']=v['mass']/tot
 state['rapfi_policy_proposal']=dict(evidence='C07_fresh_arena:'+z['lock'],credits=rcredit,scope='separate lane, policy association, not used for current frozen arena')
 mh.stage(state,'C07','fresh whole-game phenotype association replaces no evidence; separate Rapfi policy proposals, all only for subsequent research')
 mh.write(D/'MATHHARNESS95.json',state);print('NEW_BANK',state['bank'],'RAPFI',rcredit,flush=True)
if __name__=='__main__':main()
