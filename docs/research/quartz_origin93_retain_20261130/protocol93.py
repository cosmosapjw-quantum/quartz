from paths93 import T
import subprocess,json,sys
Z=[[0.]*20 for _ in range(3)]
CFG=dict(teacher=False,retention=True,buy=Z,retain=Z)
def run(bin):
 p=subprocess.Popen([str(bin),'--server'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 def ask(q):
  p.stdin.write(json.dumps(q)+'\n');p.stdin.flush()
  line=p.stdout.readline();assert line;return json.loads(line)
 def register(i,m=CFG):return ask(dict(cmd='research_seq93_register',id=i,model=m))
 def query(**kw):
  q=dict(cmd='research_gomoku7_origin76',history=[0,8,25,40],cap=16,quartz=True,cache=True,allocation=3,history_encoding=True,prefix87=True,geom89_seed=101,compact90=True,seq93_id=1);q.update(kw);return ask(q)
 try:
  a=register(1);assert a==dict(status='REGISTERED',id=1),a
  assert register(1)==dict(status='EXISTS',id=1)
  m=dict(CFG,teacher=True);assert 'conflict' in register(1,m)['error']
  assert 'invalid' in register(8)['error']
  assert 'invalid' in register(2,dict(CFG,buy=[[1e7]*20]*3))['error']
  assert 'unknown' in query(seq93_id=3)['error']
  assert 'conflict' in query(seq92=CFG)['error']
  assert 'invalid' in query(geom89_seed=None)['error']
  assert 'invalid' in query(teacher91=True)['error']
  # actual resident synthetic boundary: uniform prior, reference callback.
  r=query();calls=0;trace=[]
  while r.get('type') in ('k47_eval','prefix87_mid'):
   if r['type']=='k47_eval':
    calls+=1;n=len(r['legal']);r=ask(dict(cmd='k47_eval_reply',id=r['id'],a=r['a'],b=r['b'],p=r['p'],prior=[1/n]*n,value=.1))
   else:
    st=r['seq92_state'];k=r['k'];a=r['incumbent'];go=k==0;flag=st['active'] or go
    trace.append(k);r=ask(dict(cmd='prefix87_choice',go=go,move=a,seq92_reply=dict(k=k,base=a,basego=False,prev=st['prev'],before=st['active'],after=flag,go=go,move=a,gain=0.,retain_gain=0.,teacher_gain=0.)))
  assert 'error' not in r and r['cap']==1 and r['physical_nn']==calls and trace==[0,1] and r['seq92']['active']
  print('REGISTRY93 PASS lifecycle/idempotence/conflict/bounds/missing/invalid and actual synthetic callback',calls)
 finally:
  if p.poll() is None:
   p.stdin.write('{"cmd":"quit"}\n');p.stdin.flush();p.wait(timeout=10)
if __name__=='__main__':run(sys.argv[1])
