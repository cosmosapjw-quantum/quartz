"""Behavioral fallback parity under synthetic evaluator priors; separate from real NN stats."""
from paths89 import T
from kernel89 import check,m,sp
from collect89 import inputs,b
from early87 import action,should_go
import subprocess,json,collections
def trial(bin,mode,native,doc,ref):
 p=subprocess.Popen([str(bin),'--server'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 def send(z):p.stdin.write(json.dumps(z)+'\n');p.stdin.flush()
 req=dict(cmd='research_gomoku7_origin76',history=[0,8,25,40],cap=16,quartz=True,cache=True,allocation=3,history_encoding=True,prefix87=True)
 if native:req['geom89_seed']=101
 send(req);callbacks=0
 while True:
  r=json.loads(p.stdout.readline())
  if r.get('type')=='k47_eval':
   n=len(r['legal']);pr=[1/n]*n if mode=='uniform' else [1.]+[0.]*(n-1)
   send(dict(cmd='k47_eval_reply',id=r['id'],a=r['a'],b=r['b'],p=r['p'],prior=pr,value=.1))
  elif r.get('type')=='prefix87_mid':
   callbacks+=1;a=int(action(m,r,101,sp,doc,ref,b));go=bool(should_go(m,r,101,a,sp));send(dict(cmd='prefix87_choice',go=go,move=a))
  else:break
 send(dict(cmd='quit'));assert p.wait(timeout=10)==0 and 'error' not in r,r
 return r,callbacks
def main():
 doc,ref,_=inputs();ct=collections.Counter()
 for mode in ('uniform','sparse'):
  a,ac=trial(T/'mcts_frozen88',mode,False,doc,ref);z,zc=trial(T/'mcts_demo',mode,True,doc,ref)
  assert all(a[k]==z[k] for k in ('move','cap','visits','physical_nn','cache_receipt','prefix87','allocation65'))
  for ss,d in zip(z['prefix87']['trace'],z['geom89']['decisions']):
   x,aa,go,v=check(ss,101,doc,ref);assert d['move']==aa and d['go']==go and d['fallback']==x.fallback
   ct['fallback'+str(d['fallback'])]+=1
  print(mode,'move',a['move'],'cap',a['cap'],'callbacks',ac,zc,flush=True)
 assert ct['fallback1']>0
 print('boundary cases exact fallback parity',dict(ct))
if __name__=='__main__':main()
