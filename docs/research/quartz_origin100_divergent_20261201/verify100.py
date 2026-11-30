from paths100 import *
import live95 as old
def stat(root,a):
 e=next((e for e in root['edges'] if e['move']==a),None)
 return [0,0.] if e is None else [e['n'],e['w']]
def verify_pair(z,root,physical,played):
 assert z['incumbent']!=z['rival'];d=z['delta'];assert 0<=d<=1
 assert z['old']==[stat(root,a) for a in (z['incumbent'],z['rival'])]
 clip=lambda x,i:max(z['bounds'][i][0],min(z['bounds'][i][1],x))
 ints=[[clip((d*w-2)/(d*n+2),i),clip((d*w+2)/(d*n+2),i)] for i,(n,w) in enumerate(z['old'])]
 assert all(abs(a-b)<=1e-9 for x,y in zip(ints,z['intervals']) for a,b in zip(x,y))
 skip=z['guard'] and ints[0][0]-ints[1][1]>1e-10
 assert z['skipped']==skip
 assert z['root_n_before']==root['root_n'] and z['root_n_after']==root['root_n']+(0 if skip else 4)
 assert z['nn_before']==root['evaluator_calls'] and z['nn_after']==physical==root['evaluator_calls']+z['extra']
 assert 0<=z['extra']<=4 and sum(z['block_calls'])==z['extra']
 for (n,w),(nn,ww) in zip(z['old'],z['new']):
  assert nn==n+(0 if skip else 2) and abs(ww-w)<=(0 if skip else 2+1e-9)
 if skip:assert z['chosen']==z['incumbent'] and z['extra']==0 and not z['values']
 else:
  vals=[clip((d*w+ww-w)/(d*n+2),i) for i,((n,w),(nn,ww)) in enumerate(zip(z['old'],z['new']))]
  assert all(abs(a-b)<=1e-9 for a,b in zip(vals,z['values']))
  assert z['chosen']==(z['rival'] if z['values'][1]>z['values'][0] else z['incumbent'])
 assert played==z['chosen']
 if z['audit']:
  assert z['after']['root_n']==z['root_n_after'] and z['after']['evaluator_calls']==physical
def verify_rap(a,q):
 z=a.get('resident100')
 if z is None:
  assert a['NN_calls']==0;old.safe.verify(a,q);return
 old.safe.verify(dict(a,best=z['incumbent']),q)
 if z.get('inactive'):
  assert a['physical_nn']==a['NN_calls'] and a['best']==z['incumbent'];return
 assert z['delta']==q['resident100']['delta'] and z['guard']==q['resident100']['guard']
 verify_pair(z,a['result'],a['physical_nn'],a['best'])
 assert z['played']==a['best']
 bounds={v[0]:v[1:] for v in a['partial']['bounds']}
 assert z['bounds']==[bounds[z['incumbent']],bounds[z['rival']]] and bounds[a['best']][1]>-1
