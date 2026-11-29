from paths86 import T
import subprocess,json,sys
def trial(binary,k,invalid=False):
 p=subprocess.Popen([str(binary),'--server'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 def send(q):p.stdin.write(json.dumps(q)+'\n');p.stdin.flush()
 send(dict(cmd='research_gomoku7_origin76',history=[0,8,25,40],cap=16,quartz=True,cache=True,allocation=3,history_encoding=True))
 pre=None;pair=None;mid=[]
 while True:
  r=json.loads(p.stdout.readline())
  if r.get('type')=='k47_eval':send(dict(cmd='k47_eval_reply',id=r['id'],a=r['a'],b=r['b'],p=r['p'],prior=[1/len(r['legal'])]*len(r['legal']),value=.1))
  elif r.get('type')=='origin76_prefix':
   pre=r;a=r['incumbent'];b=next(m for m in r['safe'] if m!=a);pair=[a,a if invalid else b]
   send(dict(cmd='origin76_choice',visits=7,genes=[],anchor=a,pair86=pair))
  elif r.get('type')=='pair86_mid':
   mid.append(r);send(dict(cmd='pair86_continue',go=r['k']<k))
  else:break
 send(dict(cmd='quit'));assert p.wait(timeout=10)==0
 return pre,pair,mid,r
if __name__=='__main__':
 old=sys.argv[1]=='red';binary=T/('mcts_frozen85' if old else 'mcts_demo');rs=[]
 for k in (1,2,3):
  pre,pair,mid,r=trial(binary,k)
  if old:assert 'error' in r and 'pair86' in r['error'],r;print('expected old protocol rejection',k,r)
  else:
   assert 'error' not in r,r;z=r['resident76'];assert z['pair86']==pair and z['choice']['visits']==7 and r['cap']==4+k
   assert [p[0] for p in z['paths'][4:]]==[pair[0],pair[1],pair[1]][:k]
   assert [x['k'] for x in z['pair_trace86']]==list(range(1,k+1)) and mid==z['pair_trace86'][:min(k,2)]
   assert z['pair_go86']==([True]*(k-1)+[False] if k<3 else [True,True])
   assert r['physical_nn']==z['pair_trace86'][-1]['physical'];rs.append(z)
 if not old:
  assert rs[0]['pair_trace86']==rs[2]['pair_trace86'][:1] and rs[1]['pair_trace86']==rs[2]['pair_trace86'][:2]
  assert 'error' in trial(binary,1,True)[-1]
  print('actual resident STOP1/STOP2/CONTINUE3, prefix/trace/physical parity, duplicate pair rejection PASS')
