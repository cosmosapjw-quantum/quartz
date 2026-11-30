from paths99 import *
import multi98,live95 as old
from collect98 import setup
def main():
 lane=sys.argv[1];bin=Path(sys.argv[2])
 if lane=='multi':
  j=read(D/'MULTIPLAN99.json')['lanes']['hex_rollout']['jobs'][0]
  with multi98.Quartz('hex_rollout',bin) as q:
   b=q.query(j['h'],None,32,True,'generic',False,j['seed'],'none')
   r=q.query(j['h'],None,32,True,'generic',False,j['seed'],'inc')
   z=r['resident99'];assert z['incumbent']==b['move'] and r['root']==b['root']
   assert r['calls']==b['calls']+z['extra'] and z['after']['root_n']==b['visits']+4 and z['extra']<=4
   print('MULTI99_SMOKE',b['move'],r['move'],b['calls'],z['extra'])
 else:
  p,m,rp,hm=setup();j=next(j for j in read(D/'PLAN99.json')['rapfi'] if j['split']=='DEV');h=j['opening']
  with old.safe.Server(bin) as s:
   b=old.safe.search(s,h,j,1,'Q64')
   q=dict(b['request'],target99=[1,15])
   r=s.request(q);assert 'error' not in r,r
   z=r['resident99'];assert z['incumbent']==b['move'] and r['result']==b['receipt']['result']
   assert r['physical_nn']==r['NN_calls']+z['extra'] and z['after']['root_n']==r['visits']+4 and z['extra']<=4
   print('RAP99_SMOKE',b['move'],r['best'],r['NN_calls'],z['extra'])
if __name__=='__main__':main()
