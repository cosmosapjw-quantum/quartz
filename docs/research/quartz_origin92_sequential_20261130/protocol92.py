"""Focused validation and actual synthetic fallback state protocol (no real NN claims)."""
from paths92 import T
import json,subprocess,sys
BIN=sys.argv[1] if len(sys.argv)>1 else str(T/'mcts_native92')
Z=[[0.]*20 for _ in range(3)]
def req(**kw):
 q=dict(cmd='research_gomoku7_origin76',history=[0,8,25,40],cap=16,quartz=True,cache=True,allocation=3,history_encoding=True,prefix87=True,geom89_seed=101,compact90=True,seq92=dict(teacher=False,retention=True,buy=Z,retain=Z))
 q.update(kw);return q
def trial(q,reply=None):
 p=subprocess.Popen([BIN,'--server'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 calls=[];cb=[]
 def send(x):p.stdin.write(json.dumps(x)+'\n');p.stdin.flush()
 try:
  send(q)
  while True:
   line=p.stdout.readline();assert line,(p.poll(),p.stderr.read());r=json.loads(line)
   if r.get('type')=='k47_eval':
    calls.append(r);n=len(r['legal']);send(dict(cmd='k47_eval_reply',id=r['id'],a=r['a'],b=r['b'],p=r['p'],prior=[1/n]*n,value=.1))
   elif r.get('type')=='prefix87_mid':
    cb.append(r);assert reply is not None;send(reply(r))
   else:break
  send(dict(cmd='quit'));assert p.wait(timeout=10)==0
  return r,calls,cb
 finally:
  if p.poll() is None:p.kill();p.wait()
def main():
 for label,changes in [('no_seed',{'geom89_seed':None}),('teacher_conflict',{'teacher91':True}),('invalid_weight',{'seq92':dict(teacher=False,retention=False,buy=[[1e7]*20]*3,retain=Z)})]:
  r,e,c=trial(req(**changes));assert 'invalid seq92' in r.get('error','') and not e and not c,(label,r)
 def reply(r):
  st=r['seq92_state'];k=r['k'];a=r['incumbent'];go=k==0;before=st['active'];after=before or go
  assert before==(k!=0) and (st['prev'] is None)==(k==0)
  d=dict(k=k,base=a,basego=False,prev=st['prev'],before=before,after=after,go=go,move=a,gain=0.,retain_gain=0.,teacher_gain=0.)
  return dict(cmd='prefix87_choice',go=go,move=a,seq92_reply=d)
 r,e,c=trial(req(),reply)
 assert 'error' not in r,r
 assert [x['k'] for x in r['seq92']['trace']]==[0,1] and r['seq92']['active'] and r['cap']==1
 assert r['physical_nn']==len(e) and r['prefix87']['trace']==c
 assert [x['seq92_state']['active'] for x in c]==[False,True]
 print('PROTOCOL92 PASS invalid requests 3; fallback activation, subsequent stop, actual synthetic eval replies',len(e))
if __name__=='__main__':main()
