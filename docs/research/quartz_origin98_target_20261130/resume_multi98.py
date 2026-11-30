from paths98 import *
import multi98 as m
from data95 import lines
import ast,re
def main():
 p=read(D/'MULTI_PLAN98.json');fr=read(D/'MULTI_FREEZE98.json')
 assert fr['plan']==sha(D/'MULTI_PLAN98.json') and p['source']==sha(D/'multi98.py')
 # Preserve completed three lanes and the failed chess artifact. Repair only one
 # illegal constructed position. White queen b2 does not attack black king e4.
 repair=D/'chess_repair';repair.mkdir(exist_ok=False)
 j=p['lanes']['chess']['jobs'][4];old=j['fen'];assert old=='8/8/8/8/4k3/8/2Q5/4K3 w - - 0 1'
 j['fen']='8/8/8/8/4k3/8/1Q6/4K3 w - - 0 1'
 # Independent finite legal-state preflight of all constructed FENs.
 g=m.br.pyspiel.load_game('chess');checks=0
 for k in p['lanes']['chess']['jobs']:
  if k['fen'] is None:continue
  s=m.br.replay(g,k['h'],k['fen']);assert not s.is_terminal()
  for a in s.legal_actions():
   t=s.child(a);checks+=1
   if not t.is_terminal():
    for b in t.legal_actions():t.child(b).is_terminal();checks+=1
 p['repair']=dict(original_plan=fr['plan'],invalid_fen=old,replacement=j['fen'],preflight_states=checks,scope='invalid FEN correction only; prior failed shard retained; no performance-based selection')
 dump(repair/'MULTI_PLAN98.json',p)
 f=dict(fr,plan=sha(repair/'MULTI_PLAN98.json'));dump(repair/'MULTI_FREEZE98.json',f)
 # Preserve old results, validate counts and record hashes from the completed workers.
 fs=[];log=(RUN/'MULTI98_FIRST_FAILURE.log').read_text()
 for lane,z in re.findall(r'MULTI_DONE (\S+) (\{[^\n]+\})',log):
  c=ast.literal_eval(z);path=RUN/f'MULTI_{lane}.jsonl.gz';rows=list(lines(path));roots=[r for r in rows if r['kind']=='root'];games=[r for r in rows if r['kind']=='game']
  assert len(roots)==c['roots'] and len(games)==c['games'] and sum(r['terminal'] for r in games)==c['terminal']
  count=sum(sum(v['calls'] for v in r['arms'].values())+sum(r['arms'][a]['calls'] for a in ('B32','PL32','PL40')) for r in roots)+sum(v['receipt']['calls'] for r in games for v in r['rows'])
  assert count==c['calls'] and sum(len(r['rows']) for r in games)==c['moves']
  fs.append(dict(lane=lane,file=path.name,sha256=sha(path),counts=c,plan=fr['plan']))
 assert len(fs)==3 and {v['lane'] for v in fs}=={'go5','hex_rollout','hex_mohex'}
 m.D=repair
 z=m.worker('chess');z['plan']=f['plan'];fs.append(z)
 dump(D/'MULTI_LOCK98.json',dict(files=fs,freeze=sha(D/'MULTI_FREEZE98.json'),repair_freeze=sha(repair/'MULTI_FREEZE98.json'),source=sha(D/'multi98.py'),resume=sha(Path(__file__)),failure=sha(RUN/'MULTI98_FIRST_FAILURE.log'),failed_chess=sha(RUN/'FAILED_MULTI_chess.jsonl.gz')))
 print('MULTI_RESUMED',[(x['lane'],x['counts']) for x in fs],flush=True)
if __name__=='__main__':main()
