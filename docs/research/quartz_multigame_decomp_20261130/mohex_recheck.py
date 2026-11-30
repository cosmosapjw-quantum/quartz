"""Pinned external MoHex two-distance heuristic; separate evaluator lane, no stochastic search."""
import bridge,run
from bridge import *
MOHEX=ASSET/'mohex-build/src/mohex/mohex'
class MoHex(bridge.Gnu):
 def __init__(self):
  bridge.Engine.__init__(self,MOHEX)
  assert self.gtp('name')=='MoHex';self.gtp('boardsize 5')
 def eval(self,g,h):
  self.gtp('clear_board');s=g.new_initial_state()
  for a in h:
   self.gtp('play '+('b' if s.current_player()==0 else 'w')+' '+s.action_to_string(a));s.apply_action(a)
  def dist(col):
   x=self.gtp('eval-twod '+col).split();assert len(x)%2==0
   assert all(re.fullmatch('[a-e][1-5]',k) for k in x[::2]),x
   z=[float(t) for t in x[1::2]];assert all(math.isfinite(t) for t in z)
   return min([t for t in z if t>=0],default=12.)
  b,w=dist('b'),dist('w')
  return math.tanh((w-b)/3.)*(1 if s.current_player()==0 else -1),len(h)+3
class MoEval(bridge.Evaluator):
 def __init__(self,lane):
  assert lane=='hex5';self.lane=lane;self.e=MoHex();self.nn=None;self.work='gtp_commands'
 def evaluate(self,g,s,h,legal,fen):
  assert not s.is_terminal() and legal==s.legal_actions()
  v,w=self.e.eval(g,h);assert math.isfinite(v) and -1<=v<=1
  return dict(prior=[1./len(legal)]*len(legal),value=v),w
if __name__=='__main__':
 bridge.Evaluator=MoEval
 old=run.OUT;run.OUT=BASE/'quartz_multigame_mohex_20261130'
 if sys.argv[1]=='plan':
  run.OUT.mkdir(exist_ok=False);p=json.loads((old/'PLAN.json').read_text());p['lanes']={'hex5':p['lanes']['hex5']};p.update(original_plan_sha256=sha(old/'PLAN.json'),variant_source=sha(Path(__file__)),mohex_binary=sha(MOHEX),mohex_commit='95614769bafc9850a3cc54974660bb1795db6086')
  p['scope']+='; MoHex two-distance GTP evaluator, bounded tanh of min distance difference, uniform prior, not MoHex full search; diagnostic repeat panel'
  write_json(run.OUT/'PLAN.json',p)
 else:
  p=json.loads((run.OUT/'PLAN.json').read_text());assert p['variant_source']==sha(Path(__file__)) and p['mohex_binary']==sha(MOHEX)
  if sys.argv[1]=='audit':import analyze
  else:run.run('hex5',sys.argv[1])
