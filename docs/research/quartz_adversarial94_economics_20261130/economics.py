"""Recompute ADV94 cost/utility from locked original shards, plus matched-cap if complete."""
import json,gzip,hashlib,pathlib,collections,math,numpy as np
P=pathlib.Path('/home/cosmosapjw/quantum/research/quartz_origin77_context_20261129/docs/research/quartz_adversarial94_20261130')
R=pathlib.Path('/home/cosmosapjw/quantum/research/quartz_adversarial94_run_20261130')
HERE=pathlib.Path(__file__).parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def records(r,lock):
 z=read(r/lock)
 rows=[]
 for f in z['files']:
  p=r/f['file'];assert sha(p)==f['sha256']
  with gzip.open(p,'rt') as stream:rows.extend(map(json.loads,stream))
 return rows
def seat(g,c):
 rows=[x for x in g['rows'] if x['player']==c]
 return ( (1+c*g['winner'])/2, sum(x['nn'] for x in rows), sum(x['cpu_ns'] for x in rows)/1e6, sum(x['wall_ns'] for x in rows)/1e6,len(rows)), rows
def qtile(x):return [float(v) for v in np.quantile(x,[.5,.95,.99])] if len(x) else None
def add(rows,rows0):
 return [*rows,*rows0]
def agg(v):
 a=np.array(v,dtype=float);s,c,t,w,m=a.sum(axis=0);g=len(a)
 return dict(games=g,score=s/g,W=int((a[:,0]==1).sum()),D=int((a[:,0]==.5).sum()),L=int((a[:,0]==0).sum()),calls_game=c/g,cpu_ms_game=t/g,wall_ms_game=w/g,calls_move=c/m if m else None,cpu_ms_move=t/m if m else None,wall_ms_move=w/m if m else None)
def ci_pair(f,seed=20261130):
 # paired family within stratum; color and checkpoint preserved.
 rng=np.random.default_rng(seed);sums=[]
 for st,byfam in sorted(f.items()):
  g=np.array(list(byfam.values()))
  sums.append(g[rng.integers(len(g),size=(8000,len(g)))].sum(1))
 a=sum(sums);score,call,cpu,wall,count=a.T
 def ci(x):return [float(v) for v in np.quantile(x,[.025,.975])]
 return dict(score=ci(score/count),calls_game=ci(call/count),cpu_ms_game=ci(cpu/count),wall_ms_game=ci(wall/count))
def eval_pair(eps, q, b, key, mirror, price):
 A=[];B=[];ar=[];br=[];fam=collections.defaultdict(dict);route=collections.defaultdict(list);strata=collections.defaultdict(lambda:[[],[]])
 for ep in eps:
  j=ep['job'];h=j['opening'];side=1-2*(len(h)%2); base=ep['games'][mirror(side)]
  for c in [side,-side]:
   a,aa=seat(ep['games'][key(q,b,c)],c);z,zz=seat(base,c);A.append(a);B.append(z);ar+=aa;br+=zz
   for row in aa:route[row['kind']].append(row)
   st=j['stratum'];strata[st][0].append(a);strata[st][1].append(z)
   v=np.array([a[i]-z[i] for i in range(4)]+[1]);f=fam[st];f[j['id']]=f.get(j['id'],np.zeros(5))+v
 a=agg(A);z=agg(B)
 def latency(rows):
  return dict(n=len(rows),wall_ms_p50_p95_p99=qtile([r['wall_ns']/1e6 for r in rows]),cpu_ms_p50_p95_p99=qtile([r['cpu_ns']/1e6 for r in rows]),calls=sum(r['nn'] for r in rows))
 save=z['calls_game']-a['calls_game'];delta=2*(a['score']-.5);scpu=z['cpu_ms_game']-a['cpu_ms_game'];swall=z['wall_ms_game']-a['wall_ms_game']
 return dict(q=a,base=z,paired_delta_ci=ci_pair(fam),latency_q=latency(ar),latency_b=latency(br),paid_q=latency([r for r in ar if r['nn']>0]),paid_b=latency([r for r in br if r['nn']>0]),routes={k:latency(v) for k,v in route.items()},break_even_per_call=max(0,-delta/save) if save>0 else None,break_even_per_cpu_ms=max(0,-delta/scpu) if scpu>0 else None,break_even_per_wall_ms=max(0,-delta/swall) if swall>0 else None,priced_net=delta+price*save,price=price,strata={k:dict(q=agg(v[0]),base=agg(v[1])) for k,v in strata.items()})
def compare_q(eps):
 f=collections.defaultdict(dict);v=[]
 for ep in eps:
  j=ep['job'];side=1-2*(len(j['opening'])%2)
  for c in [side,-side]:
   a,_=seat(ep['games'][f'Q64:{c}'],c);b,_=seat(ep['games'][f'Q96:{c}'],c)
   z=np.array([a[i]-b[i] for i in range(4)]+[1]);v.append(z);g=f[j['stratum']];g[j['id']]=g.get(j['id'],np.zeros(5))+z
 return dict(mean=(np.sum(v,axis=0)[:4]/len(v)).tolist(),ci=ci_pair(f))
def main():
 nn=records(R,'NN_LOCK.json');ra=records(R,'RAPFI_LOCK.json');assert len(nn)==192 and len(ra)==48
 for l in ['NN','RAPFI']:
  z=read(R/f'{l}_LOCK.json');assert z['plan']==sha(P/'PLAN.json') and z['source']==sha(P/'benchmark.py')
 key=lambda q,b,c:f'{q}:{c}'
 z={'scope':'locked inherited challenge set; secondary paired family bootstrap and wall telemetry, no external power/energy estimate',
 'inputs':{x:sha(R/x) for x in ['NN_LOCK.json','RAPFI_LOCK.json','CF_NN_LOCK.json','CF_RAPFI_LOCK.json']},
 'COMPACT_GEOM':eval_pair(nn,'COMPACT_GEOM','B32',key,lambda c:f'B32:{c}',.01),
 'Q64':eval_pair(ra,'Q64','B128',key,lambda c:f'B128:{c}',.002),
 'Q96':eval_pair(ra,'Q96','B128',key,lambda c:f'B128:{c}',.002),
 'Q64_minus_Q96':compare_q(ra)}
 if (HERE/'SAMECAP_LOCK.json').exists():
  ss=records(HERE,'SAMECAP_LOCK.json');assert len(ss)==48
  assert read(HERE/'SAMECAP_LOCK.json')['plan']==sha(HERE/'SAMECAP_PLAN.json')
  k=lambda q,b,c:f'{q}:{b}:{c}'
  z['Q96_vs_B96']=eval_pair(ss,'Q96','B96',k,lambda c:f'B96:B96:{c}',.002)
  # use old B128/B128 mirrors for B96 vs B128
  old={r['job']['id']:r for r in ra}
  merged=[]
  for r in ss:
   j=r['job'];s=1-2*(len(j['opening'])%2);assert old[j['id']]['job']==j
   g=dict(r['games']);g[f'B128:B128:{s}']=old[j['id']]['games'][f'B128:{s}'];merged.append(dict(job=j,games=g))
  z['B96_vs_B128']=eval_pair(merged,'B96','B128',k,lambda c:f'B128:B128:{c}',.002)
 name='ECONOMICS_WITH_SAMECAP.json' if 'Q96_vs_B96' in z else 'ECONOMICS_INHERITED.json'
 out=HERE/name
 if out.exists(): assert read(out)==z
 else:out.write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 for k,v in z.items():
  if not isinstance(v,dict) or 'q' not in v:continue
  print(k, 'Q',v['q'],'BASE',v['base'],'CI',v['paired_delta_ci'],'wall quantile Q/B',v['latency_q']['wall_ms_p50_p95_p99'],v['latency_b']['wall_ms_p50_p95_p99'],'BE',v['break_even_per_call'],v['break_even_per_cpu_ms'],v['break_even_per_wall_ms'],'net',v['priced_net'])
 print('Q64-Q96',z['Q64_minus_Q96'])
if __name__=='__main__':main()
