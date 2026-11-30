"""Audit exact legal trajectories and cost receipts, lane-specific weight evidence."""
from paths98 import *
import multi98 as m,weights98 as ww
from data95 import lines
import collections as C,statistics as S,math
def cost(r):
 return (r['calls'],r['python_cpu_ns']+r['rust_cpu_ns']+r['external_cpu_ns'],r['inner_work'])
def inspect(g,h,j,r,arm):
 s=m.br.replay(g,h,j['fen']);assert not s.is_terminal() and r['move'] in s.legal_actions()
 cap,lock,proof,target=m.ARMS[arm]
 assert 0<=r['visits']<=cap and all(v>=0 for v in cost(r))
 if r['route'] in ('WIN1','SOLE'):
  assert r['calls']==r['visits']==0 and proof=='generic' and 'target98' not in r
  if r['route']=='WIN1':assert s.child(r['move']).is_terminal() and s.child(r['move']).returns()[s.current_player()]==1
  else:assert len(s.legal_actions())==1
  return
 root=r['root'];assert root['root_n']==r['visits'] and root['evaluator_calls']<=r['visits']+1
 assert r['original']==root['best']
 cs=root['candidates'];n={x['move']:x['n'] for x in root['edges']};p=dict(cs)
 assert r['original'] in p
 if r['route']=='VOTE_LOCK':
  assert lock and r['visits']<cap
  nv=sorted((n.get(a,0) for a in p),reverse=True)
  assert len(nv)==1 or nv[0]-nv[1]>=cap-r['visits']
 z=r.get('target98')
 if not z:assert r['calls']==root['evaluator_calls'] and r['move']==r['original'];return
 assert target in ('paired','direct') and z['mode']==target and z['incumbent']==r['original']
 pool=[a for a in p if a!=z['incumbent']]
 assert z['rival']==max(pool,key=lambda a:(n.get(a,0),p[a],-a))
 assert z['base_calls']==root['evaluator_calls'] and r['calls']==z['base_calls']+z['extra']
 if target=='direct':
  assert z['children']==z['values']==[] and z['extra']==0 and z['switched'] and r['move']==z['rival']
 else:
  assert len(z['children'])==len(z['values'])==2
  for a,v,x in zip((z['incumbent'],z['rival']),z['values'],z['children']):
   assert x['move']==a and v==x['value'] and 0<=x['visits']<=2 and 0<=x['calls']<=3
   ch=s.child(a)
   if x['terminal']:assert ch.is_terminal() and x['calls']==x['visits']==0 and v==ch.returns()[s.current_player()]
   else:
    assert not ch.is_terminal() and x['root']['root_n']==x['visits'] and x['root']['evaluator_calls']==x['calls']
    assert abs(v+sum(e['w'] for e in x['root']['edges'])/x['visits'])<1e-12
  assert z['extra']==sum(x['calls'] for x in z['children'])<=6 and z['switched']==(z['values'][1]>z['values'][0]) and r['move']==(z['rival'] if z['switched'] else z['incumbent'])
def audit():
 l=read(D/'MULTI_LOCK98.json');fr=read(D/'MULTI_FREEZE98.json');orig=read(D/'MULTI_PLAN98.json');repair=read(D/'chess_repair/MULTI_PLAN98.json');rf=read(D/'chess_repair/MULTI_FREEZE98.json')
 assert l['freeze']==sha(D/'MULTI_FREEZE98.json') and l['repair_freeze']==sha(D/'chess_repair/MULTI_FREEZE98.json') and fr['plan']==sha(D/'MULTI_PLAN98.json') and rf['plan']==sha(D/'chess_repair/MULTI_PLAN98.json')
 assert l['source']==sha(D/'multi98.py') and l['resume']==sha(D/'resume_multi98.py') and l['failure']==sha(RUN/'MULTI98_FIRST_FAILURE.log') and l['failed_chess']==sha(RUN/'FAILED_MULTI_chess.jsonl.gz')
 assert fr['binary']==sha(m.NEW) and fr['rust']==sha(ROOT/'src/bin/quartz_multigame_decomp.rs')
 result={};tot=C.Counter()
 for f in l['files']:
  lane=f['lane'];p=repair if lane=='chess' else orig;assert f['plan']==(rf['plan'] if lane=='chess' else fr['plan'])
  z=p['lanes'][lane];g=m.br.pyspiel.load_game(m.br.GAMES[m.gamekey(lane)]);src=RUN/f['file'];assert sha(src)==f['sha256']
  roots=[];idx={};ct=C.Counter()
  for r in lines(src):
   j=r['job'];assert j==z['jobs'][j['id']]
   if r['kind']=='root':
    assert set(r['arms'])==set(m.ARMS)
    for a,v in r['arms'].items():inspect(g,j['h'],j,v,a)
    b=r['arms']['PL32']
    for a in ('T32','D32'):
     v=r['arms'][a];t=v.get('target98');assert v['visits']==b['visits'] and v['calls']==b['calls']+(t['extra'] if t else 0)
     if t:assert t['incumbent']==b['move']
     else:assert v['move']==b['move']
    ct.update(roots=1,queries=5,old_checks=3,calls=sum(v['calls'] for v in r['arms'].values())+sum(r['arms'][a]['calls'] for a in ('B32','PL32','PL40')))
    roots.append(r);continue
   a=r['arm'];color=r['color'];k=(j['id'],a,color);assert k not in idx;idx[k]=r
   h=j['h'].copy();s=m.br.replay(g,h,j['fen'])
   for x in r['rows']:
    assert not s.is_terminal() and x['h']==h and x['player']==s.current_player() and x['arm']==(a if x['player']==color else 'B32')
    v=x['receipt'];inspect(g,h,j,v,x['arm']);h.append(v['move']);s.apply_action(v['move']);ct.update(calls=v['calls'],moves=1)
   assert h==r['history']
   terminal=s.is_terminal()
   if lane=='go5' and len(h)>=120 and h[-2:]!=[25,25]:terminal=False
   assert r['terminal']==terminal and (r['returns']==s.returns() if terminal else r['returns'] is None) and (terminal or len(r['rows'])==z['horizon'] or lane=='go5' and len(h)>=120)
   ct.update(games=1,terminal=int(terminal))
  assert dict(ct)==f['counts'],(lane,ct,f['counts'])
  assert len(roots)==8 and len(idx)==27
  tot.update(ct)
  def aggregate(rows):
   n=len(rows);complete=sum(v['terminal'] for v,c in rows);pay=[v['returns'][c] for v,c in rows if v['terminal']]
   moves=calls=cpu=inner=buy=switch=extra=0
   for v,c in rows:
    for x in v['rows']:
     if x['player']!=c:continue
     r=x['receipt'];a,b,d=cost(r);moves+=1;calls+=a;cpu+=b;inner+=d
     t=r.get('target98')
     if t:buy+=t['mode']=='paired';switch+=int(t['switched']);extra+=t['extra']
   return dict(n=n,terminal=complete,censored=n-complete,score_lower=(sum(pay)+complete)/(2*n),score_upper=(sum(pay)+complete+2*(n-complete))/(2*n),calls=calls,calls_game=calls/n,calls_move=calls/max(1,moves),cpu_ms_move=cpu/1e6/max(1,moves),cpu_ms_game=cpu/1e6/n,inner_work=inner,buy=buy,switch=switch,extra=extra,utility=(sum(pay)-orig['price_per_call']*calls)/n if complete==n else None)
  fam={};arms={a:[] for a in m.ARMS}
  for j in (z['jobs'][i] for i in z['game_ids']):
   first=m.br.replay(g,j['h'],j['fen']).current_player();fd={}
   for a in arms:
    rows=[(idx[j['id'],a,first if a=='B32' else c],c) for c in (first,1-first)]
    arms[a]+=rows;fd[a]=aggregate(rows)
   fam[str(j['id'])]=fd
  out={a:aggregate(rows) for a,rows in arms.items()}
  eligible=[f for f,v in fam.items() if all(v[a]['censored']==0 for a in m.ARMS)]
  rootstats={}
  for a in m.ARMS:
   v=[r['arms'][a] for r in roots]
   rootstats[a]=dict(calls=sum(r['calls'] for r in v),cpu_ms=sum(cost(r)[1] for r in v)/1e6,changed_vs_PL32=sum(r['arms'][a]['move']!=r['arms']['PL32']['move'] for r in roots),extra=sum(r.get('target98',{}).get('extra',0) for r in v))
  # Within-lane utility contrasts only on complete paired families; preserve all bounds.
  tokens={'STOP':'PL32','TARGET':'T32','DIRECT':'D32','BROAD':'PL40'}
  credit={}
  for t,a in tokens.items():
   if not eligible:continue
   vals=[fam[f][a]['utility']-S.mean(fam[f][b]['utility'] for b in tokens.values() if b!=a) for f in eligible]
   mu=S.mean(vals);n=len(vals);mass=math.exp(max(-1,min(1,mu*n/(n+8)/.05)))
   credit[t]=dict(mean=mu,families=n,mass=mass)
  if credit:
   w=sum(v['mass'] for v in credit.values());prob={k:v['mass']/w for k,v in credit.items()}
  else:prob={k:.25 for k in tokens}
  result[lane]=dict(counts=dict(ct),roots=rootstats,games=out,families=fam,complete_paired_families=eligible,proposal=dict(credits=credit,probabilities=prob,scope='complete-family subset, pilot only; censoring may select states; neutral prior new lane, no cross-game pooling'))
  print(lane,'ROOTS',rootstats,'GAMES',[(a,x['terminal'],round(x['score_lower'],4),round(x['score_upper'],4),round(x['calls_move'],3),round(x['cpu_ms_move'],3),x['buy'],x['switch']) for a,x in out.items()],'COMPLETE',eligible,flush=True)
 s=read(ww.P);eid='98:multigame_target_pilot:'+sha(D/'MULTI_LOCK98.json')
 assert eid not in s['origin98_updates'];s['origin98_updates'].append(eid)
 s['multigame_target_proposal']=dict(evidence=eid,lanes={k:v['proposal'] for k,v in result.items()},scope='separate new lane-specific proposal weights; no alteration of NN bank, not independent across Hex evaluators')
 ww.save(s)
 dump(D/'MULTI_AUDIT98.json',dict(counts=dict(tot),lanes=result,lock=sha(D/'MULTI_LOCK98.json'),scope='108 game executions incl mirrors, per-policy mirrors count both seats for summaries, right-censored payoff bounds, own observed calls and CPU; root old/new controls included in physical count'))
 print('MULTI_AUDIT_OK',dict(tot),flush=True)
if __name__=='__main__':audit()
