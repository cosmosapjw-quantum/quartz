"""Opt-in native Quartz bridge. OpenSpiel rule truth; fixed evaluator per lane."""
from pathlib import Path
import os,sys,subprocess,json,math,time,random,hashlib,re,collections,ctypes
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',QUARTZ_NO_COMPILE='1')
D=Path(__file__).resolve().parent; ROOT=D.parents[2]; BASE=ROOT.parent
ASSET=BASE/'quartz_multigame_assets_20261130'; BIN=BASE/'quartz_multigame_target_20261130/release/quartz_multigame_decomp'
# Keep existing torch environment packages first, load pyspiel from downloaded isolated wheel.
sys.path.append(str(ASSET/'venv/lib/python3.12/site-packages'))
import pyspiel
GAMES={'chess':'chess','go5':'go(board_size=5,komi=0.5,max_game_length=120)','hex5':'hex(board_size=5,swap=False)','gomoku7':'gomoku(size=7,connect=4)'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_json(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def initial(g,fen=None):
 if fen is None:return g.new_initial_state()
 return g.deserialize_state('FEN: '+fen+'\n\n')
def replay(g,h,fen=None):
 s=initial(g,fen)
 for a in h:
  assert not s.is_terminal() and a in s.legal_actions(),(h,a,str(s))
  s.apply_action(a)
 return s
def clocks(p):
 out=ctypes.c_int();libc=ctypes.CDLL(None);err=libc.clock_getcpuclockid(p.pid,ctypes.byref(out));assert err==0,err;return out.value
def cpu(p):return time.clock_gettime_ns(clocks(p))
class Engine:
 def __init__(self,path,args=()):
  self.path=Path(path);self.p=subprocess.Popen([str(path),*args],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1)
 def send(self,x):
  self.p.stdin.write(x+'\n');self.p.stdin.flush()
 def line(self):
  s=self.p.stdout.readline()
  if not s:raise RuntimeError(f'engine EOF: {self.path}')
  return s.rstrip('\n')
 def until(self,pred):
  out=[]
  while True:
   x=self.line();out.append(x)
   if pred(x):return out
 def close(self):
  if self.p.poll() is None:
   try:self.send('quit');self.p.wait(timeout=5)
   except Exception:self.p.terminate();self.p.wait(timeout=5)
class Fish(Engine):
 def __init__(self):
  super().__init__(ASSET/'unpacked/usr/games/stockfish')
  self.send('uci');self.ident=self.until(lambda l:l=='uciok')
  for s in ['setoption name Threads value 1','setoption name Hash value 8','setoption name UCI_Chess960 value false']:self.send(s)
  self.send('isready');self.until(lambda l:l=='readyok')
 def eval(self,state):
  self.send('ucinewgame');self.send('isready');self.until(lambda l:l=='readyok')
  self.send('position fen '+str(state));self.send('go nodes 24')
  out=self.until(lambda l:l.startswith('bestmove '))
  info=[l for l in out if re.search(r'\bscore (cp|mate) -?\d+',l) and re.search(r'\bnodes \d+',l)]
  assert info,(str(state),out)
  x=info[-1];typ,v=re.search(r'\bscore (cp|mate) (-?\d+)',x).groups();v=int(v)
  value=(1. if v>0 else -1.) if typ=='mate' else math.tanh(v/400.)
  nodes=int(re.search(r'\bnodes (\d+)',x).group(1))
  return value,nodes
class Gnu(Engine):
 def __init__(self):
  super().__init__(ASSET/'unpacked/usr/games/gnugo',['--mode','gtp','--chinese-rules','--level','1','--seed','1729'])
  self.gtp('boardsize 5');self.gtp('komi 0.5')
 def gtp(self,s):
  self.send(s);out=[]
  while True:
   l=self.line()
   if not l:break
   out.append(l)
  assert out and out[0].startswith('='),(s,out)
  return '\n'.join(out)[1:].strip()
 def eval(self,g,h):
  self.gtp('clear_board');s=g.new_initial_state()
  for a in h:
   x=s.action_to_string(a).split()
   assert len(x)==2,(x,h)
   self.gtp('play '+('black' if x[0].upper()=='B' else 'white')+' '+x[1])
   s.apply_action(a)
  r=self.gtp('estimate_score')
  m=re.match(r'([BW])\+([0-9.]+)',r)
  if m:
   margin=float(m[2])*(1 if m[1]=='B' else -1)
  elif r in ('0','Jigo','Draw'):margin=0
  else:raise RuntimeError(f'unknown estimate {r!r}')
  return math.tanh(margin/8.)*(1 if s.current_player()==0 else -1),len(h)+2
class Evaluator:
 def __init__(self,lane):
  self.lane=lane;self.e=None;self.nn=None;self.work='rollout_plies'
  if lane=='chess':self.e=Fish();self.work='stockfish_reported_nodes'
  elif lane=='go5':self.e=Gnu();self.work='gtp_commands'
  elif lane=='gomoku7':
   sys.path.insert(0,str(ROOT/'docs/research/quartz_kinetic46_confirm_20261127'))
   from k46_engine import load_eval
   self.nn=load_eval(101);self.work='torch_forward_rows'
 def evaluate(self,g,s,h,legal,fen):
  assert not s.is_terminal() and legal==s.legal_actions()
  p=[1./len(legal)]*len(legal)
  if self.lane=='chess':v,w=self.e.eval(s)
  elif self.lane=='go5':v,w=self.e.eval(g,h)
  elif self.lane=='hex5':
   # Independent deterministic per-state random playouts, no training/model claim.
   rng=random.Random(int.from_bytes(hashlib.sha256(json.dumps(h,separators=(',',':')).encode()).digest()[:8],'big'))
   v=0.;w=0;i=s.current_player()
   for _ in range(4):
    t=s.clone()
    while not t.is_terminal():
     t.apply_action(rng.choice(t.legal_actions()));w+=1
    v+=t.returns()[i]/4
  else:
   a=sum(1<<x for x in h[::2]);b=sum(1<<x for x in h[1::2]);side=1-2*(len(h)%2)
   n0=self.nn.rows
   p,v=self.nn(a,b,side,legal);p=list(map(float,p));w=self.nn.rows-n0;assert w==1
  assert math.isfinite(v) and -1<=v<=1
  assert all(math.isfinite(x) and x>=0 for x in p) and abs(sum(p)-1)<1e-5
  return dict(prior=p,value=float(v)),w
 def close(self):
  if self.e:self.e.close()
class Quartz:
 def __init__(self,lane):
  self.lane=lane;self.g=pyspiel.load_game(GAMES[lane]);self.ev=Evaluator(lane)
  self.p=subprocess.Popen([str(BIN)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
 def close(self):
  if self.p.poll() is None:
   self.p.stdin.write('{"cmd":"quit"}\n');self.p.stdin.flush();self.p.wait(timeout=5)
  self.ev.close()
 def __enter__(self):return self
 def __exit__(self,*x):self.close()
 def query(self,h,fen,cap,lock=False,proof='none',post=False,seed=911):
  root=replay(self.g,h,fen);assert not root.is_terminal()
  start=time.perf_counter_ns();cp=time.process_time_ns();rp=cpu(self.p);ep=cpu(self.ev.e.p) if self.ev.e else 0
  c=collections.Counter();cache={};start_state=initial(self.g,fen);first=start_state.current_player()
  def state(hist):
   key=tuple(hist)
   if key not in cache:
    if not key:s=start_state.clone()
    elif key[:-1] in cache:
     s=cache[key[:-1]][0].clone();assert not s.is_terminal() and key[-1] in s.legal_actions();s.apply_action(key[-1])
    else:s=replay(self.g,hist,fen)
    i=(first+len(key))%2
    assert s.is_terminal() or s.current_player()==i
    cache[key]=(s,len(cache)+1,i)
   return cache[key]
  def send(v):
   self.p.stdin.write(json.dumps(v,separators=(',',':'),allow_nan=False)+'\n');self.p.stdin.flush()
  send(dict(cmd='search',h=h,n=self.g.num_distinct_actions(),cap=cap,lock=lock,proof=proof,post=post,seed=seed))
  while True:
   line=self.p.stdout.readline()
   if not line:raise RuntimeError(f'Quartz process EOF rc={self.p.poll()} lane={self.lane}')
   r=json.loads(line);typ=r['type']
   if typ=='result':break
   s,id,i=state(r['h'])
   if typ=='state':
    c['rule_requests']+=1;terminal=s.is_terminal()
    send(dict(id=id,player=1-2*i,legal=[] if terminal else s.legal_actions(),terminal=terminal,value=s.returns()[i] if terminal else 0.))
   elif typ=='eval':
    assert r['player']==1-2*i and r['legal']==s.legal_actions()
    c['evaluator_calls']+=1
    v,w=self.ev.evaluate(self.g,s,r['h'],r['legal'],fen);c['inner_work']+=w;send(v)
   else:raise RuntimeError(typ)
  assert r['move'] in root.legal_actions() and r['calls']==c['evaluator_calls']
  if r['route']=='WIN1':
   t=root.child(r['move']);assert t.is_terminal() and t.returns()[root.current_player()]==1
  if r['route']=='SOLE':assert len(root.legal_actions())==1
  r.update(wall_ns=time.perf_counter_ns()-start,python_cpu_ns=time.process_time_ns()-cp,rust_cpu_ns=cpu(self.p)-rp,external_cpu_ns=(cpu(self.ev.e.p)-ep if self.ev.e else 0),rule_requests=c['rule_requests'],inner_work=c['inner_work'],inner_work_unit=self.ev.work)
  return r
