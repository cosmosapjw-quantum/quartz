"""Synthetic fallback state continuity, not neural evaluation evidence."""
from paths91 import T
import subprocess,json
H=[0,8,25,40]
def run(compact,invalid=False):
 p=subprocess.Popen([str(T/'mcts_demo'),'--server'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 cb=[];ev=[]
 def send(q):p.stdin.write(json.dumps(q)+'\n');p.stdin.flush()
 try:
  send(dict(cmd='research_gomoku7_origin76',history=H,cap=16,quartz=True,cache=True,allocation=3,history_encoding=True,prefix87=True,geom89_seed=101,compact90=compact,teacher91=True))
  while True:
   line=p.stdout.readline();assert line;r=json.loads(line)
   if r.get('type')=='k47_eval':
    ev.append(r);legal=r['legal'];send(dict(cmd='k47_eval_reply',id=r['id'],a=r['a'],b=r['b'],p=r['p'],prior=[1/len(legal)]*len(legal),value=.1))
   elif r.get('type')=='prefix87_mid':
    cb.append(r)
    assert r['rescued91']==(r['k']!=0)
    q=dict(cmd='prefix87_choice',go=r['k']<4,move=r['incumbent'])
    if not invalid:q['rescued91']=True
    send(q)
   else:break
  send(dict(cmd='quit'));assert p.wait(timeout=10)==0
  if invalid:assert 'requires rescued91 flag' in r['error'];return
  assert cb and cb[0]['k']==0 and cb[-1]['k']==4
  assert r['teacher91']['rescued'] and [x['k'] for x in r['teacher91']['trace']]==[0,1,2,4]
  assert r['teacher91']['trace'][0]['after'] and all(x['before'] and x['after'] for x in r['teacher91']['trace'][1:])
  return r,cb,ev
 finally:
  if p.poll() is None:p.kill();p.wait()
a,b,c=run(False);d,e,f=run(True);assert b==e and c==f
assert all(a[k]==d[k] for k in ('move','cap','nn','physical_nn','cache_receipt','geom89','teacher91'))
assert a['prefix87']['trace'][-1]['paths']==d['prefix87']['paths']
run(True,True)
print('SYNTHETIC PASS early rescue flag, subsequent native/fallback state, stage4, missing-flag rejection; stages',d['teacher91']['trace'],'callbacks',[x['k'] for x in e],'synthetic replies',len(f))
