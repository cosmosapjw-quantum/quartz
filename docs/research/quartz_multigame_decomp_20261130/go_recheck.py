"""Separate controlled rerun of the frozen Go panel; original results stay immutable."""
import bridge,run
from bridge import *
class GnuReset(bridge.Gnu):
 def eval(self,g,h):
  self.gtp('clear_cache')
  self.gtp('set_random_seed 1729')
  v,n=super().eval(g,h)
  return v,n+2
def diagnostic():
 g=pyspiel.load_game(GAMES['go5']);h=[7,5,8,21,14,6,15,13];seed=439793366851838598
 with Quartz('go5') as q:
  for i in range(4):
   for lock in (False,True):
    a=q.query(h,None,32,lock,'generic',seed=seed)
    print('resident',i,lock,a['move'],a['visits'],a['route'],flush=True)
 for i in range(4):
  for lock in (False,True):
   with Quartz('go5') as q:
    a=q.query(h,None,32,lock,'generic',seed=seed)
    print('fresh',i,lock,a['move'],a['visits'],a['route'],flush=True)
if __name__=='__main__':
 if sys.argv[1]=='diagnose':diagnostic();sys.exit(0)
 bridge.Gnu=GnuReset
 old=run.OUT;run.OUT=BASE/'quartz_multigame_go_reset_20261130'
 if sys.argv[1]=='plan':
  run.OUT.mkdir(exist_ok=False)
  p=json.loads((old/'PLAN.json').read_text());p['lanes']={'go5':p['lanes']['go5']}
  p['original_plan_sha256']=sha(old/'PLAN.json');p['variant_source']=sha(Path(__file__));p['scope']+='; GNU Go clear_cache and set_random_seed before each leaf; repeat panel is diagnostic not fresh holdout'
  write_json(run.OUT/'PLAN.json',p)
 else:
  p=json.loads((run.OUT/'PLAN.json').read_text());assert p['variant_source']==sha(Path(__file__))
  if sys.argv[1]=='audit':
   import analyze
  else:run.run('go5',sys.argv[1])
