"""Same-root target prefix fidelity contract; synthetic evaluator only for protocol red/green."""
from paths85 import T
import subprocess,json,sys
def trial(binary,k):
 p=subprocess.Popen([str(binary),'--server'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 def send(q):p.stdin.write(json.dumps(q)+'\n');p.stdin.flush()
 send(dict(cmd='research_gomoku7_origin76',history=[0,8,25,40],cap=16,quartz=True,cache=True,allocation=3,history_encoding=True))
 pre=None;a=None
 while True:
  r=json.loads(p.stdout.readline())
  if r.get('type')=='k47_eval':send(dict(cmd='k47_eval_reply',id=r['id'],a=r['a'],b=r['b'],p=r['p'],prior=[1/len(r['legal'])]*len(r['legal']),value=0.1))
  elif r.get('type')=='origin76_prefix':
   pre=r;b=r['incumbent'];a=next(m for m in r['safe'] if m!=b)
   send(dict(cmd='origin76_choice',visits=4+k,genes=[],anchor=b,target84=a,trace85=True))
  else:break
 send(dict(cmd='quit'));assert p.wait(timeout=10)==0
 return pre,a,r
if __name__=='__main__':
 old=sys.argv[1]=='red';bin=T/('mcts_frozen84' if old else 'mcts_demo')
 results=[]
 for k in (1,2,4):
  pre,a,r=trial(bin,k)
  if old:assert 'error' in r and 'trace85' in r['error'],r;print('expected old protocol rejection',k,r)
  else:
   assert 'error' not in r,r
   z=r['resident76'];assert z['target84']==a and len(z['paths'])==4+k and all(p[0]==a for p in z['paths'][4:])
   assert [t['k'] for t in z['trace85']]==[i for i in (0,1,2,4) if i<=k];assert r['physical_nn']==z['trace85'][-1]['physical'];results.append(z)
 if not old:
  assert results[0]['trace85']==results[2]['trace85'][:2] and results[1]['trace85']==results[2]['trace85'][:3]
  print('native fidelity prefix, snapshots and physical receipt PASS')
