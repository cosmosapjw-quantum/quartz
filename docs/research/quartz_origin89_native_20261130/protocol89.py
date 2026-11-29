from paths89 import T
import subprocess,json,sys
def run(bin):
 p=subprocess.Popen([str(bin),'--server'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 def send(z):p.stdin.write(json.dumps(z)+'\n');p.stdin.flush()
 send(dict(cmd='research_gomoku7_origin76',history=[0,8,25,40],cap=16,quartz=True,cache=True,allocation=3,history_encoding=True,prefix87=True,geom89_seed=101))
 calls=0;callbacks=0
 while True:
  r=json.loads(p.stdout.readline())
  if r.get('type')=='k47_eval':
   calls+=1;send(dict(cmd='k47_eval_reply',id=r['id'],a=r['a'],b=r['b'],p=r['p'],prior=[1/len(r['legal'])]*len(r['legal']),value=.1))
  elif r.get('type')=='prefix87_mid':
   callbacks+=1;send(dict(cmd='prefix87_choice',go=False,move=r['incumbent']))
  else:break
 send(dict(cmd='quit'));assert p.wait(timeout=10)==0
 assert 'error' not in r,r
 assert r['geom89']['source'] and r['geom89']['seed']==101 and r['physical_nn']==calls
 assert len(r['geom89']['decisions'])==len(r['prefix87']['trace'])
 assert sum(not d['native'] for d in r['geom89']['decisions'])==callbacks
 print('native protocol',calls,callbacks,r['geom89'])
if __name__=='__main__':run(T/('mcts_frozen88' if sys.argv[1]=='red' else 'mcts_demo'))
