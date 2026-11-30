"""Serial matched-state timing. Plan only until parent launch after both arenas."""
from paths100 import *
import argparse,collections as C,gzip,random,select,statistics as S,subprocess,time
import live95 as old,resident99,verify100,multi100
PLAN=D/"TIMING_PLAN100.json";FREEZE=D/"TIMING_FREEZE100.json";RAW=RUN/"TIMING100.jsonl.gz"
RAP=RUN/"mcts_native100";MULTI=RUN/"quartz_multigame_resident100"
ARMS=("FULL99","LEAN100");METRICS=("total_cpu_ns","python_cpu_ns","native_cpu_ns","external_cpu_ns","wall_ns","response_bytes","request_bytes")
def immutable(p,x):
 p=Path(p);assert not p.exists(),p;write(p,x)
def lines(p):
 with gzip.open(p,"rt") as f:
  for line in f:yield json.loads(line)

def make_plan():
 p=read(D/'PLAN100.json');m=read(D/'MULTIPLAN100.json');assert len(p['rapfi'])==12 and len(m['lanes'])==7
 immutable(PLAN,dict(schema='timing100_v1',repetitions=3,seed=2026120110017,planned_states=19,planned_queries=114,
  arms=list(ARMS),comparison='same current100 binary: target99 mode3/full vs resident100 delta1 guard compact; no original99 binary compiler confound',
  state_rule=dict(rapfi='For each12 PLAN100 families: earliest own active GUARD99 row by history length,color,history in completed arena. If absent, opening included in proof-bypass stratum. No outcome consulted.',
   generic='Each7 lanes: lowest-id locked root panel with active GUARD99 receipt; if absent, lowest-id root as proof-bypass stratum.'),
  rapfi_job_ids=[j['id'] for j in p['rapfi']],lanes=sorted(m['lanes']),
  inputs={str(f):sha(f) for f in (D/'PLAN100.json',D/'MULTIPLAN100.json',D/'BINARY_NATIVE100.json',Path(__file__),RAP,MULTI)},
  execution=dict(workers=1,order='Shuffle Rapfi state/repetition blocks; shuffle generic lane order; randomize arm order within each pair.',
   warmup='Startup excluded; no search warmup. First-query order randomized; all114 queries metered.',
   availability='Both completed arena locks verified before engine creation; run only after parent signal; host not asserted reserved.',
   measurement='Python + native + external evaluator CPU; wall separately; direct JSON IPC byte counts. Receipt verification outside timed interval.',
   failure='Preserve partial raw; fail on any move/root/count/pair mismatch; never impute timing.'),
  statistics=dict(bootstrap_reps=4000,interval=.95,
   per_state='Paired median delta and percentile bootstrap over3 technical repetitions; conditional jitter, not generalization confidence.',
   rapfi='Cluster bootstrap of per-state medians across12 families; all and active strata separate.',
   generic='One state per lane; conditional repetition interval only; no pooled cross-game inference.',
   totals='Summed Python/native/external/total CPU, wall, calls, bytes. Negative LEAN100-FULL99 means reduction.'),
  provenance='reused actual checked states; no new strength, outcome, or MathHarness playing-strength credit'))
 print('TIMING_PLAN100',sha(PLAN),'queries',114)

def select_states():
 plan=read(PLAN)
 for f,h in plan['inputs'].items():assert sha(f)==h,('timing input changed',f)
 main=read(D/'ARENA_LOCK100.json');ml=read(D/'MULTILOCK100.json');assert not ml.get('errors') and len(ml['files'])==7
 for p in (D/'ARENA_FREEZE100.json',D/'MULTIFREEZE100.json'):
  for f,h in read(p)['files'].items():assert sha(f)==h,('arena source changed',f)
 jobs={j['id']:j for j in read(D/'PLAN100.json')['rapfi']};choices=C.defaultdict(list);locks={}
 for f in main['files']:
  if f['lane']!='RAPFI':continue
  path=RUN/f['file'];assert sha(path)==f['sha256'];locks[str(path)]=f['sha256']
  for g in lines(path):
   if g['arm']!='GUARD99':continue
   for row in g['rows']:
    z=row['receipt'].get('resident99')
    if row['side']==g['color'] and z and not z.get('inactive'):
     choices[g['job']['id']].append((len(row['history']),g['color'],row['history'],row['request'],str(path)));break
 selected=[]
 for i in plan['rapfi_job_ids']:
  j=jobs[i]
  if choices[i]:
   _,color,h,q,source=min(choices[i],key=lambda x:(x[0],x[1],x[2]));q=dict(q);q.pop('target99');active=True
  else:
   h=j['opening'];q=dict(cmd='research_rapfi_k48',history=h,seed=old.rf.e.seed(j,len(h)),cap=64,horizons=None,lock=True,trace=False,budget88=True);source='PLAN100 opening: no paid GUARD99 state';active=False
  selected.append(dict(lane='rapfi',id=i,job=j,history=h,request=q,active_expected=active,source=source))
 by_lane={f['lane']:f for f in ml['files']}
 for lane in plan['lanes']:
  f=by_lane[lane];path=Path(f['file']);assert sha(path)==f['sha256'];locks[str(path)]=f['sha256']
  roots=[r for r in lines(path) if r['kind']=='root'];assert roots
  active=[r for r in roots if 'resident99' in r['arms']['GUARD99']]
  root=min(active or roots,key=lambda r:r['job']['id']);j=root['job']
  selected.append(dict(lane=lane,id=j['id'],job=j,history=j['h'],active_expected=bool(active),source=str(path)))
 assert len(selected)==19
 fr=dict(plan=sha(PLAN),source=sha(Path(__file__)),selected=selected,locks=locks,arena_lock=sha(D/'ARENA_LOCK100.json'),multi_lock=sha(D/'MULTILOCK100.json'),
  bridge_sources={str(f):sha(f) for f in (D/'multi100.py',D/'verify100.py')},binaries={str(p):sha(p) for p in (RAP,MULTI)})
 immutable(FREEZE,fr);return plan,fr

class TimingRapfi(old.safe.Server):
 def __init__(self,folder):
  e=old.rf.e;env=dict(os.environ,QUARTZ_RAPFI_EVAL_EXE=str(e.BRIDGE),QUARTZ_RAPFI_EVAL_WEIGHT=str(e.W),RAYON_NUM_THREADS='4',QUARTZ_DISABLE_QIPC_SHM='1')
  self.err=open(folder/'rapfi.stderr.log','a');self.p=subprocess.Popen(['nice','-n','5',str(RAP),'--server'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.err,env=env,start_new_session=True,bufsize=0);self.buf=b'';self.clocks=[]
  try:
   a=self.request(dict(cmd='research_rapfi_shared_open'));assert a['status']=='OPEN' and a['ready']=='250615 mix9svq freestyle15'
   kids=Path(f'/proc/{self.p.pid}/task/{self.p.pid}/children').read_text().split();assert len(kids)==1
   self.clocks=[e.clock(self.p.pid),e.clock(int(kids[0]))]
  except BaseException:self.abort();raise
 def request(self,q):
  t=time.perf_counter_ns();pc=time.process_time_ns();before=[time.clock_gettime_ns(c) for c in self.clocks]
  wire=(json.dumps(q,separators=(',',':'))+'\n').encode();self.p.stdin.write(wire);self.p.stdin.flush();deadline=time.monotonic()+40
  while b'\n' not in self.buf:
   dt=deadline-time.monotonic()
   if dt<=0 or not select.select([self.p.stdout],[],[],dt)[0]:raise RuntimeError('timing native timeout')
   x=os.read(self.p.stdout.fileno(),65536)
   if not x:raise RuntimeError('timing native EOF '+str(self.p.poll()))
   self.buf+=x;assert len(self.buf)<8*1024*1024
  line,self.buf=self.buf.split(b'\n',1);r=json.loads(line)
  cpus=[time.clock_gettime_ns(c)-a for c,a in zip(self.clocks,before)]
  python=time.process_time_ns()-pc;wall=time.perf_counter_ns()-t
  r['cpu_ns']=cpus;r['transport_ns']=wall
  r['_timing100']=dict(python_cpu_ns=python,native_cpu_ns=cpus[0] if cpus else 0,external_cpu_ns=cpus[1] if cpus else 0,total_cpu_ns=python+sum(cpus),wall_ns=wall,response_bytes=len(line)+1,request_bytes=len(wire))
  return r

class CountInput:
 def __init__(self,p,c):self.p=p;self.c=c
 def write(self,s):self.c['request_bytes']+=len(s);return self.p.write(s)
 def flush(self):return self.p.flush()
class CountOutput:
 def __init__(self,p,c):self.p=p;self.c=c
 def readline(self):
  s=self.p.readline();self.c['response_bytes']+=len(s);return s

def generic_query(q,j,arm):
 # Protocol consists of ASCII numeric/boolean/hash JSON; character count is byte count.
 c=C.Counter();ip,op=q.p.stdin,q.p.stdout;q.p.stdin=CountInput(ip,c);q.p.stdout=CountOutput(op,c)
 try:r=q.query(j['history'],j['job'],'GUARD99' if arm=='FULL99' else 'D100',audit=False)
 finally:q.p.stdin,q.p.stdout=ip,op
 r['_timing100']=dict(python_cpu_ns=r['python_cpu_ns'],native_cpu_ns=r['rust_cpu_ns'],external_cpu_ns=r['external_cpu_ns'],total_cpu_ns=r['python_cpu_ns']+r['rust_cpu_ns']+r['external_cpu_ns'],wall_ns=r['wall_ns'],response_bytes=c['response_bytes'],request_bytes=c['request_bytes'])
 return r

def pair_verify(a,b,lane):
 rap=lane=='rapfi';root='result' if rap else 'root'
 keys=('best','visits','cause','NN_calls','result','physical_nn') if rap else ('move','original','calls','visits','route','root')
 for k in keys:assert a.get(k)==b.get(k),(lane,k)
 x,y=a.get('resident99'),b.get('resident100');assert bool(x)==bool(y)
 if not x:return dict(active=False,full_snapshots_in_primitive=[0,0],calls=a.get('physical_nn',a.get('NN_calls',a.get('calls'))))
 assert x.get('inactive',False)==y.get('inactive',False)
 if x.get('inactive'):return dict(active=False,full_snapshots_in_primitive=[0,0],calls=a['physical_nn'])
 for k in ('incumbent','rival','old','new','bounds','intervals','skipped','values','extra','chosen'):assert x[k]==y[k],(lane,k)
 before=a[root];assert y['nn_after']==x['after']['evaluator_calls'] and y['root_n_after']==x['after']['root_n']
 assert 'after' not in y and y['audit'] is False
 return dict(active=True,candidates=len(before['candidates']),materialized_edges=len(before['edges']),root_visits=before['root_n'],extra_visits=y['root_n_after']-y['root_n_before'],extra_calls=y['extra'],skipped=y['skipped'],pair_old=y['old'],pair_new=y['new'],full_snapshots_in_primitive=[2,0],calls=a.get('physical_nn',a.get('calls')))

def quantile(v,p):
 x=sorted(v);i=(len(x)-1)*p;lo=int(i);hi=min(lo+1,len(x)-1);return x[lo]+(x[hi]-x[lo])*(i-lo)
def interval(values,rng,reps):
 z=[S.median(rng.choices(values,k=len(values))) for _ in range(reps)];return [quantile(z,.025),quantile(z,.975)]
def summarize(rows,plan):
 rng=random.Random(plan['seed']+1);by=C.defaultdict(list)
 for r in rows:by[(r['lane'],r['id'])].append(r)
 summary=[];totals={a:{k:sum(r['arms'][a]['_timing100'][k] for r in rows) for k in METRICS} for a in ARMS}
 for (lane,i),rr in by.items():
  assert len(rr)==plan['repetitions'];out=dict(lane=lane,id=i,active=rr[0]['work']['active'],work=rr[0]['work'],metrics={})
  for k in METRICS:
   av=[r['arms']['FULL99']['_timing100'][k] for r in rr];bv=[r['arms']['LEAN100']['_timing100'][k] for r in rr];dv=[b-a for a,b in zip(av,bv)]
   out['metrics'][k]=dict(full99_median=S.median(av),lean100_median=S.median(bv),paired_deltas=dv,paired_median=S.median(dv),conditional_bootstrap95=interval(dv,rng,plan['statistics']['bootstrap_reps']))
  summary.append(out)
 rap=[r for r in summary if r['lane']=='rapfi'];clusters={}
 for name,z in [('all',rap),('active',[r for r in rap if r['active']])]:
  if not z:continue
  clusters[name]={}
  for k in METRICS:
   ds=[r['metrics'][k]['paired_median'] for r in z];clusters[name][k]=dict(states=len(z),median=S.median(ds),cluster_median_bootstrap95=interval(ds,rng,plan['statistics']['bootstrap_reps']))
 return dict(plan=sha(PLAN),freeze=sha(FREEZE),raw=sha(RAW),queries=2*len(rows),pairs=len(rows),states=len(summary),totals=totals,physical_calls=sum(2*r['work']['calls'] for r in rows),
  per_state=summary,rapfi_cluster=clusters,scope=plan['provenance'],interpretation='Timing includes native bookkeeping, serialization, transport, Python parsing; excludes later receipt verification.3rep state intervals quantify conditional jitter;1state/generic lane is not game-level speed evidence. No reserved-host assertion.')

def run():
 assert not RAW.exists() and not FREEZE.exists(),'Preserve existing timing evidence; do not overwrite.'
 plan,fr=select_states();folder=RUN/'timing100';folder.mkdir(exist_ok=False)
 rng=random.Random(plan['seed']);rows=[];cwd=Path.cwd();host=dict(cpu_count=os.cpu_count(),load_before=os.getloadavg(),wall_start=time.time())
 try:
  os.chdir(folder)
  with gzip.open(RAW,'wt',compresslevel=3) as raw:
   def record(j,rep,query):
    order=list(ARMS);rng.shuffle(order);arms={a:query(a) for a in order};work=pair_verify(arms['FULL99'],arms['LEAN100'],j['lane'])
    r=dict(lane=j['lane'],id=j['id'],rep=rep,order=order,state=j,work=work,arms=arms);raw.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n');raw.flush();rows.append(r)
   rap=[j for j in fr['selected'] if j['lane']=='rapfi'];blocks=[(j,rep) for j in rap for rep in range(plan['repetitions'])];rng.shuffle(blocks)
   with TimingRapfi(folder) as s:
    for j,rep in blocks:
     def query(a):
      q=dict(j['request'])
      if a=='FULL99':q['target99']=[3,15]
      else:q['resident100']=dict(delta=1.,guard=True,audit=False,mask=15)
      r=s.request(q);assert 'error' not in r,r
      if a=='FULL99':resident99.verify_rap(r,q)
      else:verify100.verify_rap(r,q)
      return r
     record(j,rep,query)
   generic=[j for j in fr['selected'] if j['lane']!='rapfi'];rng.shuffle(generic)
   for j in generic:
    sub=folder/j['lane'];sub.mkdir();os.chdir(sub)
    with multi100.Quartz(j['lane'],MULTI,'timing') as q:
     for rep in range(plan['repetitions']):record(j,rep,lambda a:generic_query(q,j,a))
  assert 2*len(rows)==plan['planned_queries']==114
  host.update(load_after=os.getloadavg(),wall_end=time.time());out=summarize(rows,plan);out['host']=host
  immutable(D/'TIMING100.json',out);write(RUN/'TIMING100.json',out);print('TIMING100_DONE',out['queries'],out['physical_calls'],out['totals'])
 finally:os.chdir(cwd)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','run']);a=p.parse_args();make_plan() if a.mode=='plan' else run()
