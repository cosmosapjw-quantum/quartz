"""Frozen matched decomposition panel and paired continuations. No fitting."""
from bridge import *
import argparse
OUT=BASE/'quartz_multigame_run_20261130'
ARMS={
 'PRIOR':(0,False,'none',False),'B16':(16,False,'none',False),'B32':(32,False,'none',False),'B64':(64,False,'none',False),
 'L32':(32,True,'none',False),'P32':(32,False,'generic',False),'PL32':(32,True,'generic',False),
 'P16':(16,False,'generic',False),'PL16':(16,True,'generic',False),
}
GOMOKU_ARMS={'K47_32':(32,False,'k47',False),'K47L32':(32,True,'k47',False),'K47POST32':(32,False,'k47',True),'K47FULL32':(32,True,'k47',True),'K47FULL16':(16,True,'k47',True)}
def random_history(g,rng,L,win=None):
 for _ in range(15000):
  s=g.new_initial_state();h=[]
  for i in range(L):
   if s.is_terminal():break
   a=rng.choice(s.legal_actions());h.append(a);s.apply_action(a)
  if len(h)!=L or s.is_terminal():continue
  if win is not None:
   p=s.current_player();w=any((t:=s.child(a)).is_terminal() and t.returns()[p]==1 for a in s.legal_actions())
   if w!=win:continue
  return h
 raise RuntimeError('admission failed')
def make_plan():
 OUT.mkdir(exist_ok=False)
 rng=random.Random(202611309501);lanes={}
 for lane,desc in GAMES.items():
  g=pyspiel.load_game(desc);jobs=[];used=set()
  def add(h,st,fen=None):
   s=replay(g,h,fen);assert not s.is_terminal();assert (tuple(h),fen) not in used;used.add((tuple(h),fen))
   jobs.append(dict(id=len(jobs),h=h,fen=fen,stratum=st,seed=rng.randrange(2**63)))
  if lane=='gomoku7':
   prev=json.loads((ROOT/'docs/research/quartz_adversarial94_20261130/PLAN.json').read_text())
   for st in ('center_open','edge_open','quiet_mid','quiet_late','win_now','must_block','own_fork','opponent_fork'):
    for j in [x for x in prev['jobs']['NN'] if x['stratum']==st][:2]:add(j['opening'],st)
   games=[0,4]
  else:
   sizes={'chess':(4,8,16,24),'go5':(4,8,14,20),'hex5':(4,8,12,16)}[lane]
   for i,L in enumerate(sizes):
    for k in range(2):add(random_history(g,rng,L,False),'early' if i<2 else 'mid')
   if lane=='chess':
    for f,st in [
      ('7k/5Q2/6K1/8/8/8/8/8 w - - 0 1','mate1'),
      ('8/8/8/8/8/2k5/4q3/2K5 w - - 0 1','sole'),
      ('8/8/8/8/8/4k3/6Q1/6K1 w - - 0 1','endgame'),
      ('8/8/8/4k3/8/3K4/3P4/8 w - - 0 1','endgame')]:add([],st,f)
    games=[10,11]
   elif lane=='go5':
    for L in (24,26,28,30):add(random_history(g,rng,L,False),'late')
    games=[6,9]
   else:
    for L in (12,14,16,18):add(random_history(g,rng,L,True),'win1')
    games=[4,8]
  lanes[lane]=dict(game=desc,jobs=jobs,game_ids=games,arms={**ARMS,**(GOMOKU_ARMS if lane=='gomoku7' else {})},game_arms=['B16','L32','P32','PL32','PL16'] if lane!='gomoku7' else ['B16','L32','K47_32','K47FULL32','K47FULL16'],horizon={'chess':48,'go5':60,'hex5':25,'gomoku7':49}[lane])
 p=dict(scope='engine-blind enriched pilot, not natural occupancy; B64 is finite reference not oracle; board-only frozen checkpoint101 for generic Gomoku bridge, not byte-equivalent incumbent encoding; paired games reuse selected roots; cap is visits; evaluator may cost root+1; Go cap/right-censor explicit',source=sha(Path(__file__)),bridge=sha(D/'bridge.py'),binary=sha(BIN),assets=sha(ASSET/'ASSETS.sha256'),stockfish=sha(ASSET/'unpacked/usr/games/stockfish'),gnugo=sha(ASSET/'unpacked/usr/games/gnugo'),pyspiel_version=pyspiel.__version__,lanes=lanes)
 write_json(OUT/'PLAN.json',p);print('FROZEN',sha(OUT/'PLAN.json'),[(x,len(y['jobs']),len(y['arms'])) for x,y in lanes.items()])
def run(lane,mode):
 p=json.loads((OUT/'PLAN.json').read_text());assert p['source']==sha(Path(__file__)) and p['bridge']==sha(D/'bridge.py') and p['binary']==sha(BIN) and p['assets']==sha(ASSET/'ASSETS.sha256')
 z=p['lanes'][lane];path=OUT/f'{lane}_{mode}.jsonl';assert not path.exists()
 def query(q,h,j,a):
  cap,lock,proof,post=z['arms'][a]
  return q.query(h,j['fen'],cap,lock,proof,post,seed=j['seed'])
 def play(q,j,qarm,color):
  h=j['h'].copy();s=replay(q.g,h,j['fen']);rows=[]
  while not s.is_terminal() and len(rows)<z['horizon']:
   a=qarm if s.current_player()==color else 'B32';v=query(q,h,j,a)
   rows.append(dict(arm=a,player=s.current_player(),h=h.copy(),**{k:v[k] for k in ('move','original','calls','visits','route','proof_ns','wall_ns','python_cpu_ns','rust_cpu_ns','external_cpu_ns','inner_work','inner_work_unit','rule_requests')}))
   h.append(v['move']);s.apply_action(v['move'])
  # Only true terminal outcomes, not artificial max-game-length cutoffs.
  terminal=s.is_terminal()
  if lane=='go5' and len(h)>=120 and (not terminal or h[-2:]!=[25,25]):terminal=False
  return dict(id=j['id'],color=color,arm=qarm,history=h,terminal=terminal,returns=s.returns() if terminal else None,rows=rows)
 with Quartz(lane) as q,path.open('w') as f:
  if mode=='root':
   for j in z['jobs']:
    arms=list(z['arms']);random.Random(j['seed']).shuffle(arms);rs={}
    for a in arms:rs[a]=query(q,j['h'],j,a)
    # Identity is tested, not presumed: exact vote lock may not change finite-cap recommendation.
    checks={'L32_B32':rs['L32']['move']==rs['B32']['move'],'PL32_P32':rs['PL32']['move']==rs['P32']['move'],'PL16_P16':rs['PL16']['move']==rs['P16']['move']}
    if lane=='gomoku7':checks.update(K47L32_K47_32=rs['K47L32']['move']==rs['K47_32']['move'],K47FULL32_K47POST32=rs['K47FULL32']['move']==rs['K47POST32']['move'])
    f.write(json.dumps(dict(job=j,arms=rs,identity=checks),separators=(',',':'),allow_nan=False)+'\n');f.flush()
    print(lane,'root',j['id'],checks,flush=True)
  elif mode=='game':
   for id in z['game_ids']:
    j=z['jobs'][id];s=replay(q.g,j['h'],j['fen']);first=s.current_player()
    arms=[('B32',first)]+[(a,c) for a in z['game_arms'] for c in [first,1-first]]
    random.Random(j['seed']+1).shuffle(arms)
    for a,c in arms:
     r=play(q,j,a,c);f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n');f.flush()
     print(lane,'game',id,a,c,'moves',len(r['rows']),'terminal',r['terminal'],'score',None if not r['terminal'] else r['returns'][c],flush=True)
  else:raise ValueError(mode)
 write_json(OUT/f'{lane}_{mode}_LOCK.json',dict(plan=sha(OUT/'PLAN.json'),raw=sha(path),rows=sum(1 for _ in path.open()),lane=lane,mode=mode))
if __name__=='__main__':
 if sys.argv[1]=='plan':make_plan()
 else:run(*sys.argv[1:])
