"""Native100 semantic contract checks; old states reused only for implementation validation."""
from pathlib import Path
import sys,json,gzip,hashlib,collections
ROOT=Path('/home/cosmosapjw/quantum/research/quartz_multigame_decomp_20261130');D=ROOT/'docs/research/quartz_origin99_resident_20261130';OLD=ROOT.parent/'quartz_origin99_resident_run_20261130'
sys.path.insert(0,str(D));import paths99,multi98,live95
from collect98 import setup

def verify(z,before):
 inc,riv=z['incumbent'],z['rival'];d=z['delta'];assert 0<=d<=1
 es={e['move']:(e['n'],e['w']) for e in before['edges']};old=[list(es.get(m,(0,0))) for m in (inc,riv)];assert old==z['old']
 clip=lambda x,i:max(z['bounds'][i][0],min(z['bounds'][i][1],x))
 iv=[[clip((d*w-2)/(d*n+2),i),clip((d*w+2)/(d*n+2),i)] for i,(n,w) in enumerate(old)]
 assert iv==z['intervals'];skip=z['guard'] and iv[0][0]-iv[1][1]>1e-10;assert skip==z['skipped']
 assert z['root_n_after']==z['root_n_before']+(0 if skip else 4) and z['root_n_before']==before['root_n']
 assert z['extra']==sum(z['block_calls'])==z['nn_after']-z['nn_before'] and 0<=z['extra']<=4
 if skip:assert z['new']==old and z['chosen']==inc and not z['values'] and z['extra']==0
 else:
  v=[]
  for i,((n,w),(nn,ww)) in enumerate(zip(old,z['new'])):
   assert nn==n+2 and abs(ww-w)<=2+1e-10
   v.append(clip((d*w+ww-w)/(d*n+2),i))
  assert max(abs(a-b) for a,b in zip(v,z['values']))<1e-12
  assert z['chosen']==(riv if z['values'][1]>z['values'][0] else inc)
 if z['audit']:
  aft=z['after'];assert aft['candidates']==before['candidates'] and aft['root_n']==z['root_n_after'] and aft['evaluator_calls']==z['nn_after']
  ed={e['move']:(e['n'],e['w']) for e in aft['edges']}
  for m,_ in before['candidates']:
   a=es.get(m,(0,0));b=ed.get(m,(0,0))
   if m not in (inc,riv):assert a==b
  assert [list(ed.get(m,(0,0))) for m in (inc,riv)]==z['new']
 else:assert 'after' not in z

class Inject:
 def __init__(self,stream,req):self.stream=stream;self.req=req
 def write(self,s):
  d=json.loads(s)
  if d.get('cmd')=='search':d['resident100']=self.req
  return self.stream.write(json.dumps(d,separators=(',',':'))+'\n')
 def flush(self):return self.stream.flush()
def multi(q,j,req):
 p=q.p.stdin;q.p.stdin=Inject(p,req)
 try:return q.query(j['h'],j['fen'],32,True,'generic',False,j['seed'],'none')
 finally:q.p.stdin=p

def run(newrap,newmulti,out):
 setup();rows=[];ct=collections.Counter()
 p=json.loads((D/'MULTIPLAN99.json').read_text())
 for lane in ('hex_rollout','hex_mohex','chess'):
  with multi98.Quartz(lane,newmulti) as n,multi98.Quartz(lane,OLD/'quartz_multigame_resident99') as o:
   for j in p['lanes'][lane]['jobs'][:3]:
    for mode,delta,guard in [('inc',0.,False),('pool',1.,False),('guard',1.,True)]:
     old=o.query(j['h'],j['fen'],32,True,'generic',False,j['seed'],mode)
     results=[multi(n,j,dict(delta=delta,guard=guard,audit=audit)) for audit in (False,True)]
     for r in results:
      assert all(r[k]==old[k] for k in ('move','calls','visits','route','original'))
      if 'root' in old:
       assert old['root']==r['root'];z=r['resident100'];verify(z,r['root']);v=old['resident99']
       assert all(z[k]==v[k] for k in ('incumbent','rival','old','new','bounds','skipped','values','extra','chosen'))
       if z['audit']:assert z['after']==v['after']
      rows.append(dict(lane=lane,id=j['id'],old=old,result=r));ct['multi_endpoints']+=1
    for delta in (.25,.5,.75):
     r=multi(n,j,dict(delta=delta,guard=True,audit=True))
     if 'resident100' in r:verify(r['resident100'],r['root'])
     rows.append(dict(lane=lane,id=j['id'],delta=delta,result=r));ct['multi_interior']+=1
 dev=[]
 for f in ('RAPDEV99_0.jsonl.gz','RAPDEV99_1.jsonl.gz'):
  with gzip.open(OLD/f,'rt') as g:dev.extend(json.loads(l) for l in g)
 seen=set();cases=[]
 for x in dev:
  z=x['arms']['3']['receipt'].get('resident99',{});key=(z.get('cell'),z.get('skipped'),z.get('inactive',False))
  if key in seen:continue
  seen.add(key);cases.append(x)
 with live95.safe.Server(newrap) as n,live95.safe.Server(OLD/'mcts_native99') as o:
  for i,x in enumerate(cases):
   q=dict(x['arms']['1']['request']);q.pop('target99')
   for mode,delta,guard in [(1,0.,False),(2,1.,False),(3,1.,True)]:
    old=o.request(dict(q,target99=[mode,15]));assert 'error' not in old
    for audit in (False,True):
     r=n.request(dict(q,resident100=dict(delta=delta,guard=guard,audit=audit)));assert 'error' not in r,r
     assert all(old[k]==r[k] for k in ('best','NN_calls','visits','cause','result','physical_nn'))
     z=r.get('resident100');v=old.get('resident99')
     if z and not z.get('inactive'):
      verify(z,r['result']);assert all(z[k]==v[k] for k in ('incumbent','rival','old','new','bounds','skipped','values','extra','chosen'))
      if audit:assert z['after']==v['after']
     rows.append(dict(lane='rapfi',id=i,old=old,result=r));ct['rap_endpoints']+=1
   for delta in (.25,.5,.75):
    r=n.request(dict(q,resident100=dict(delta=delta,guard=True,audit=True)));assert 'error' not in r
    z=r.get('resident100')
    if z and not z.get('inactive'):verify(z,r['result'])
    rows.append(dict(lane='rapfi',id=i,delta=delta,result=r));ct['rap_interior']+=1
   r=n.request(dict(q,resident100=dict(delta=.5,guard=True,mask=0)))
   z=r.get('resident100')
   if z:assert z['inactive'] and z['extra']==0 and r['physical_nn']==r['NN_calls']
   r=n.request(dict(q,resident100=dict(delta=.5,guard=True,audit=True,cell_deltas=[0,.25,.5,1])))
   z=r.get('resident100')
   if z:
    assert z['delta']==[0,.25,.5,1][z['cell']]
    if not z.get('inactive'):verify(z,r['result'])
   ct['rap_gate_cell']+=2
  q=dict(cases[0]['arms']['1']['request']);q.pop('target99')
  invalid=[dict(delta=-.1,guard=True),dict(delta=1.1,guard=True),dict(delta=.5,guard=True,mask=16),dict(delta=.5,guard=True,cell_deltas=[0,0,0,2]),dict(delta=.5,guard=True,cell_deltas=[0,0,0]),dict(delta=.5,guard=True,unused=1)]
  for z in invalid:
   r=n.request(dict(q,resident100=z));assert 'error' in r,r;ct['invalid']+=1
  r=n.request(dict(q,target99=[1,15],resident100=dict(delta=.5,guard=True)));assert 'error' in r;ct['invalid']+=1
 import subprocess
 bad=[dict(delta=-.1,guard=True),dict(delta=1.1,guard=True),dict(delta=.5,guard=True,mask=0),dict(delta=.5,guard=True,cell_deltas=[0,0,0,0]),dict(delta=.5,guard=True,unexpected=1)]
 for z in bad:
  q=dict(cmd='search',h=[],n=25,cap=32,lock=True,proof='generic',post=False,seed=1,resident100=z)
  p=subprocess.run([str(newmulti)],input=json.dumps(q)+'\n',stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=10)
  assert p.returncode!=0 and 'panicked' in p.stderr,(z,p.returncode,p.stdout,p.stderr)
  rows.append(dict(lane='generic_invalid',request=q,returncode=p.returncode,stderr=p.stderr));ct['generic_invalid']+=1
 out.mkdir(exist_ok=True)
 path=out/'NATIVE100_PARITY.jsonl.gz'
 with gzip.open(path,'wt') as f:
  for r in rows:f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
 summary=dict(counts=dict(ct),rap_cases=len(cases),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),binaries={str(b):hashlib.sha256(b.read_bytes()).hexdigest() for b in (newrap,newmulti)},scope='implementation parity, reused states no statistical credit')
 (out/'NATIVE100_VERIFY.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
