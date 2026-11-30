from paths99 import *
import multi99 as m,weights99 as ww
from data95 import lines
import collections as C,statistics as S,math
def cost(r):return r['calls'],r['python_cpu_ns']+r['rust_cpu_ns']+r['external_cpu_ns'],r['inner_work']
def main():
 l=read(D/'MULTILOCK99.json');f=read(D/'MULTIFREEZE99.json');p=read(D/'MULTIPLAN99.json')
 assert l['freeze']==sha(D/'MULTIFREEZE99.json') and f['plan']==sha(D/'MULTIPLAN99.json') and f['source']==sha(D/'multi99.py')
 out={};total=C.Counter()
 for ff in l['files']:
  lane=ff['lane'];src=RUN/ff['file'];assert sha(src)==ff['sha256'];z=p['lanes'][lane];g=m.br.pyspiel.load_game(m.GAMES[m.key(lane)])
  roots=[];idx={};ct=C.Counter();guard=C.Counter()
  for r in lines(src):
   j=r['job'];assert j==z['jobs'][j['id']]
   if r['kind']=='root':
    a=r['arms'];assert set(a)==set(m.ARMS)
    # Same independent root audit, no live evaluator.
    class Q:pass
    q=Q();q.g=g;m.verify_root(q,j,a)
    ct.update(roots=1,queries=len(a),old_checks=3,calls=sum(v['calls'] for v in a.values())+sum(a[k]['calls'] for k in ('B32','PL32','FRESH')))
    roots.append(r);continue
   arm=r['arm'];color=r['color'];k=(j['id'],arm,color);assert k not in idx;idx[k]=r
   h=j['h'].copy();s=m.br.replay(g,h,j['fen'])
   for x in r['rows']:
    assert not s.is_terminal() and x['h']==h and x['player']==s.current_player() and x['arm']==(arm if x['player']==color else 'B32')
    v=x['receipt'];m.inspect(g,h,j,v,x['arm']);h.append(v['move']);s.apply_action(v['move']);ct.update(calls=v['calls'],moves=1)
   terminal=s.is_terminal()
   if lane.startswith('go'):
    size=9 if lane=='go9' else 5;limit=240 if size==9 else 120
    if len(h)>=limit and h[-2:]!=[size*size]*2:terminal=False
   assert r['history']==h and r['terminal']==terminal and (r['returns']==s.returns() if terminal else r['returns'] is None)
   assert terminal or len(r['rows'])==z['horizon'] or lane.startswith('go') and len(h)>=limit
   ct.update(games=1,terminal=int(terminal))
  assert dict(ct)==ff['counts'],(lane,ct,ff['counts'])
  assert len(roots)==len(z['jobs']) and len(idx)==len(z['game_ids'])*(1+2*(len(m.ARMS)-1))
  for k,a in idx.items():
   if k[1]!='RES_GUARD':continue
   b=idx[(k[0],'RES_POOL',k[2])]
   assert a['history']==b['history'] and a['terminal']==b['terminal'] and a['returns']==b['returns']
   for x,y in zip(a['rows'],b['rows']):
    r,s=x['receipt'],y['receipt'];assert r['move']==s['move'] and r['visits']==s['visits']
    delta=s['calls']-r['calls'];assert delta>=0
    if r.get('resident99',{}).get('skipped'):
     assert delta==s['resident99']['extra'];guard['skips']+=1
    else:assert delta==0
    guard.update(saved=delta,moves=1)
   guard['games']+=1
  total.update(ct)
  def aggregate(rows):
   n=len(rows);complete=sum(r['terminal'] for r,c in rows);pay=[r['returns'][c] for r,c in rows if r['terminal']]
   moves=calls=cpu=inner=active=skips=switch=extra=0
   for r,c in rows:
    for x in r['rows']:
     if x['player']!=c:continue
     v=x['receipt'];a,b,d=cost(v);moves+=1;calls+=a;cpu+=b;inner+=d
     if t:=v.get('resident99'):
      active+=not t['skipped'];skips+=t['skipped'];switch+=v['move']!=t['incumbent'];extra+=t['extra']
     elif t:=v.get('target98'):
      active+=t['mode']=='paired';switch+=t['switched'];extra+=t['extra']
   return dict(n=n,terminal=complete,censored=n-complete,score_lower=(sum(pay)+complete)/(2*n),score_upper=(sum(pay)+complete+2*(n-complete))/(2*n),calls=calls,calls_game=calls/n,calls_move=calls/max(1,moves),cpu_ms_game=cpu/1e6/n,cpu_ms_move=cpu/1e6/max(1,moves),inner_work=inner,active=active,skips=skips,switch=switch,extra=extra,utility=(sum(pay)-p['prices'][lane]*calls)/n if complete==n else None)
  fam={};arms={a:[] for a in m.ARMS}
  for j in (z['jobs'][i] for i in z['game_ids']):
   first=m.br.replay(g,j['h'],j['fen']).current_player();fd={}
   for a in arms:
    rows=[(idx[j['id'],a,first if a=='B32' else c],c) for c in (first,1-first)]
    arms[a]+=rows;fd[a]=aggregate(rows)
   fam[str(j['id'])]=fd
  summary={a:aggregate(rows) for a,rows in arms.items()}
  eligible=[k for k,v in fam.items() if all(x['censored']==0 for x in v.values())]
  rootstats={}
  for a in m.ARMS:
   v=[r['arms'][a] for r in roots]
   rootstats[a]=dict(calls=sum(r['calls'] for r in v),cpu_ms=sum(cost(r)[1] for r in v)/1e6,inner_work=sum(r['inner_work'] for r in v),changed_vs_PL32=sum(r['arms'][a]['move']!=r['arms']['PL32']['move'] for r in roots),extra=sum(r.get('resident99',r.get('target98',{})).get('extra',0) for r in v))
  out[lane]=dict(counts=dict(ct),roots=rootstats,games=summary,families=fam,complete_paired_families=eligible,guard=dict(guard))
  print(lane,'GAMES',[(a,x['terminal'],round(x['score_lower'],4),round(x['score_upper'],4),round(x['calls_game'],3),round(x['cpu_ms_game'],3),x['active'],x['skips'],x['switch']) for a,x in summary.items()],'GUARD',dict(guard),'COMPLETE',eligible,flush=True)
 state=read(ww.P);prior=state['multigame_target_proposal'];proposals={};tokens={'STOP':'PL32','FRESH':'FRESH','RES_INC':'RES_INC','RES_GUARD':'RES_GUARD','BROAD':'BROAD4'}
 for lane,o in out.items():
  old=prior['lanes'].get(lane)
  if old and old['credits']:
   c=old['credits'];pm={'STOP':c['STOP']['mass'],'FRESH':c['TARGET']['mass']/3,'RES_INC':c['TARGET']['mass']/3,'RES_GUARD':c['TARGET']['mass']/3,'BROAD':c['BROAD']['mass']}
  else:pm={t:1. for t in tokens}
  cr={};fam=o['families'];eligible=o['complete_paired_families']
  for t,a in tokens.items():
   vals=[fam[k][a]['utility']-S.mean(fam[k][b]['utility'] for b in tokens.values() if b!=a) for k in eligible]
   n=len(vals);mu=S.mean(vals) if n else 0.
   cr[t]=dict(mean=mu,families=n,prior_mass=pm[t],mass=pm[t]*math.exp(max(-1,min(1,mu*n/(n+8)/.05))))
  s=sum(x['mass'] for x in cr.values())
  proposals[lane]=dict(credits=cr,probabilities={k:v['mass']/s for k,v in cr.items()},alias={'RES_POOL':'RES_GUARD'},scope='complete paired subset only, no pooling; prior TARGET mass split across three variants, old DIRECT inactive preserved in prior')
 eid='99:multigame_resident:'+sha(D/'MULTILOCK99.json');assert eid not in state['origin99_updates'];state['origin99_updates'].append(eid)
 state['multigame_resident_proposal']=dict(evidence=eid,lanes=proposals,prior=prior,scope='separate evaluator/size lanes, no duplicate pooled twin credit');ww.save(state)
 dump(D/'MULTIAUDIT99.json',dict(counts=dict(total),lanes=out,lock=sha(D/'MULTILOCK99.json'),scope='same-evaluator complete paired families and censor bounds; observed costs for censored games'))
 print('MULTIAUDIT99_OK',dict(total),flush=True)
if __name__=='__main__':main()
