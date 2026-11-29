from paths87 import T
import subprocess,json,sys
def trial(binary,k):
 p=subprocess.Popen([str(binary),'--server'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 def send(q):p.stdin.write(json.dumps(q)+'\n');p.stdin.flush()
 send(dict(cmd='research_gomoku7_origin76',history=[0,8,25,40],cap=16,quartz=True,cache=True,allocation=3,history_encoding=True,prefix87=True))
 mids=[];move=None
 while True:
  r=json.loads(p.stdout.readline())
  if r.get('type')=='k47_eval':send(dict(cmd='k47_eval_reply',id=r['id'],a=r['a'],b=r['b'],p=r['p'],prior=[1/len(r['legal'])]*len(r['legal']),value=.1))
  elif r.get('type')=='prefix87_mid':
   mids.append(r);move=r['incumbent'];send(dict(cmd='prefix87_choice',go=r['k']<k,move=move))
  else:break
 send(dict(cmd='quit'));assert p.wait(timeout=10)==0
 return mids,r,move
if __name__=='__main__':
 old=sys.argv[1]=='red';b=T/('mcts_frozen86' if old else 'mcts_demo');tr=[]
 for k in (0,1,2,4):
  mid,r,m=trial(b,k)
  if old:assert 'error' in r and 'prefix87' in r['error'],r;print('expected old protocol rejection',k,r)
  else:
   assert 'error' not in r,r;assert r['cap']==r['visits']==k and r['prefix87']['trace']==mid and r['prefix87']['chosen']==r['move']==m
   assert [z['k'] for z in mid]==[i for i in (0,1,2,4) if i<=k]
   assert r['physical_nn']==mid[-1]['physical'] and len(mid[-1]['paths'])==k;tr.append(mid)
 if not old:
  for a in tr:assert a==tr[-1][:len(a)]
  print('actual native stop0/1/2/4, exact prefix and cost, PASS')
