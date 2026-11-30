from paths99 import *
import multi99 as m
from data95 import lines
import ast,re
def main():
 p=read(D/'MULTIPLAN99.json');f=read(D/'MULTIFREEZE99.json')
 assert f['plan']==sha(D/'MULTIPLAN99.json') and f['source']==sha(D/'multi99.py')
 log=(RUN/'MULTI99.log').read_text();fs=[]
 for lane,c in re.findall(r'MULTI99_DONE (\S+) (\{[^\n]+\})',log):
  z=ast.literal_eval(c);s=RUN/f'MULTI99_{lane}.jsonl.gz';r=list(lines(s))
  assert sum(x['kind']=='root' for x in r)==z['roots'] and sum(x['kind']=='game' for x in r)==z['games']
  fs.append(dict(lane=lane,file=s.name,sha256=sha(s),counts=z))
 assert {x['lane'] for x in fs}==set(m.LANES)-{'go9'}
 s=RUN/'MULTI99_go9.jsonl.gz';rows=list(lines(s));roots=[x for x in rows if x['kind']=='root'];games=[x for x in rows if x['kind']=='game']
 assert len(roots)==4 and len(games)==4
 g=m.br.pyspiel.load_game(m.GAMES['go9'])
 calls=moves=terminal=0
 for x in roots:
  class Q:pass
  q=Q();q.g=g;m.verify_root(q,x['job'],x['arms']);a=x['arms'];calls+=sum(v['calls'] for v in a.values())+sum(a[k]['calls'] for k in ('B32','PL32','FRESH'))
 for x in games:
  j=x['job'];h=j['h'].copy();t=m.br.replay(g,h,j['fen'])
  for rr in x['rows']:
   assert rr['h']==h and rr['player']==t.current_player() and not t.is_terminal()
   v=rr['receipt'];m.inspect(g,h,j,v,rr['arm']);h.append(v['move']);t.apply_action(v['move']);calls+=v['calls'];moves+=1
  assert h==x['history'] and x['terminal']==t.is_terminal() and (x['returns']==t.returns() if x['terminal'] else x['returns'] is None)
  terminal+=x['terminal']
 part=dict(lane='go9',file=s.name,sha256=sha(s),roots=len(roots),games=len(games),terminal=terminal,calls=calls,moves=moves,queries=7*len(roots),old_checks=3*len(roots),blocker='GNU Go EOF in estimate_score on subsequent game; stderr suppressed by old adapter; exact cause unresolved; no complete paired family or weight credit; failed unmetered partial query excluded')
 dump(D/'MULTILOCK99.json',dict(files=fs,partial=part,freeze=sha(D/'MULTIFREEZE99.json'),failure=sha(RUN/'MULTI99.log'),recovery=sha(Path(__file__))))
 print('RECOVERED',[(x['lane'],x['counts']['games']) for x in fs],part)
if __name__=='__main__':main()
