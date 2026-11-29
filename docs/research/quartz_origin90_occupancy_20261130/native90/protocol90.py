"""Compact protocol differential tests. Evaluator below is synthetic; no NN claims."""
from pathlib import Path
import argparse,json,subprocess
OLD=Path('/home/cosmosapjw/quantum/research/quartz_origin89_native_run_20261130/mcts_demo')
NEW=Path('/home/cosmosapjw/quantum/research/quartz_origin90_occupancy_run_20261130/mcts_demo')
H=[0,8,25,40]
def request(history=H,compact=True,**kw):
 q=dict(cmd='research_gomoku7_origin76',history=history,cap=16,quartz=True,cache=True,allocation=3,history_encoding=True,prefix87=True,geom89_seed=101)
 if compact:q['compact90']=True
 q.update(kw);return q
def run(binary,q,prior='uniform',cont=False):
 p=subprocess.Popen([str(binary),'--server'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 callbacks=[];evals=[];wire=0
 def send(x):p.stdin.write(json.dumps(x,separators=(',',':'))+'\n');p.stdin.flush()
 try:
  send(q)
  while True:
   line=p.stdout.readline()
   assert line,('unexpected EOF',p.poll())
   wire+=len(line.encode());r=json.loads(line)
   if r.get('type')=='k47_eval':
    evals.append(r);legal=r['legal']
    if prior=='uniform':w=[1.]*len(legal)
    elif prior=='sparse':w=[float(i==0) for i in range(len(legal))]
    else:w=[float((m+1)**2) for m in legal]
    total=sum(w);send(dict(cmd='k47_eval_reply',id=r['id'],a=r['a'],b=r['b'],p=r['p'],prior=[x/total for x in w],value=.1))
   elif r.get('type')=='prefix87_mid':
    callbacks.append(r);send(dict(cmd='prefix87_choice',go=bool(cont and r['k']<4),move=r['incumbent']))
   else:break
  send(dict(cmd='quit'));code=p.wait(timeout=10);assert code==0,(code,p.stderr.read())
  return r,callbacks,evals,wire
 finally:
  if p.poll() is None:p.kill();p.wait()
def semantic(r):
 if isinstance(r,dict):return {k:semantic(v) for k,v in r.items() if k not in ('whole_ns','proof_ns','wall_ns')}
 if isinstance(r,list):return [semantic(v) for v in r]
 return r
def compact_contract(r,cbs,evals):
 assert 'error' not in r,r
 assert r.get('compact90') is True,r
 assert 'partial' not in r and 'allocation65' not in r
 assert r['physical_nn']==len(evals)==r['cache_receipt']['physical']
 assert r['cache_receipt']['logical']==r['nn']
 if 'geom89' in r:
  dd=r['geom89']['decisions'];fallback=[d for d in dd if not d['native']]
  assert len(cbs)==len(fallback)
  assert isinstance(r['prefix87']['paths'],list)
  assert r['prefix87']['trace']==cbs
  assert [x['k'] for x in cbs]==[x['k'] for x in fallback]
  assert r['move']==dd[-1]['move']==r['prefix87']['chosen']
  assert not dd[-1]['go'] and all(d['go'] for d in dd[:-1])
  assert r['cap']==r['visits']==dd[-1]['k']
 else:assert not evals and r['kind'] in ('CERTIFICATE','PARTIAL47')
def project(full):
 x=semantic(full);x.pop('partial',None);x.pop('allocation65',None);x['compact90']=True
 if 'geom89' in x:
  x['prefix87']=dict(x['prefix87'])
  x['prefix87']['paths']=x['prefix87']['trace'][-1]['paths']
  x['prefix87']['trace']=[s for s,d in zip(x['prefix87']['trace'],x['geom89']['decisions']) if not d['native']]
 return x
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--binary',type=Path,default=NEW);ap.add_argument('--red',action='store_true');a=ap.parse_args()
 # Missing compact support, leaked full payload and skipped fallback transport are observable failures.
 r,cbs,evs,w=run(a.binary,request());compact_contract(r,cbs,evs)
 if a.red:return
 cases=[('uniform',H,'uniform',False),('uniform_continue',H,'uniform',True),('sparse',H,'sparse',False),('nonuniform',H,'nonuniform',False),('certificate',[36,12,31,22,16,24,1],'uniform',False),('partial',[22,40,18,15,26,2],'uniform',False)]
 report=[]
 for name,h,prior,cont in cases:
  old,oc,oe,ow=run(OLD,request(h,False),prior,cont)
  full,fc,fe,fw=run(a.binary,request(h,False),prior,cont)
  compact,cc,ce,cw=run(a.binary,request(h,True),prior,cont)
  assert semantic(old)==semantic(full),(name,'default audit changed')
  assert oc==fc==cc and oe==fe==ce,(name,'callback/evaluator transcript changed')
  compact_contract(compact,cc,ce)
  assert project(full)==semantic(compact),(name,'compact scientific fields changed')
  if compact['kind']!='CERTIFICATE':assert cw<fw,(name,'no wire reduction',cw,fw)
  report.append(dict(case=name,kind=compact['kind'],physical=len(ce),callbacks=len(cc),native=sum(d['native'] for d in compact.get('geom89',{}).get('decisions',[])),stages=[d['k'] for d in compact.get('geom89',{}).get('decisions',[])],full_wire=fw,compact_wire=cw))
 for label,changes in [('missing_seed',{'geom89_seed':None}),('invalid_seed',{'geom89_seed':7}),('missing_prefix',{'prefix87':False}),('wrong_history',{'history_encoding':False})]:
  bad,cbs,evs,_=run(a.binary,request(**changes))
  assert 'error' in bad and not cbs and not evs,(label,bad)
 print(json.dumps(dict(verdict='PASS',synthetic=True,cases=report,invalid_requests=4),indent=2,sort_keys=True))
if __name__=='__main__':main()
