"""Actual time equivalence and paired score improvement, family stratified."""
from plan76 import D,T,ARMS,read,sha
import gzip,json,collections as C,random,math,sys
import numpy as np
from fractions import Fraction as F
KEYS=('score2','games','Qnn','Qmoves','Qcpu','Qwall','Bnn','Bmoves','Bcpu','Bwall','Qvisits','Qextra','Qcert','Qfront','wins','draws','losses')
PANELS=('MAIN','ARCHIVE','NOVEL','TRANSFER')
def rows(mode):
 with gzip.open(T/(mode+'_AUDIT.json.gz'),'rt') as f:z=json.load(f)
 assert z['lock_sha256']==sha(T/(mode+'_LOCK.json'))
 return z['rows']
def calc(a):
 i={k:a[...,j] for j,k in enumerate(KEYS)}
 return dict(score=i['score2']/(2*i['games']),cpu=i['Qcpu']/i['Qmoves'],wall=i['Qwall']/i['Qmoves'],nn=i['Qnn']/i['Qmoves'],cpu_game=i['Qcpu']/i['games'],wall_game=i['Qwall']/i['games'],nn_game=i['Qnn']/i['games'],cpu_saving=1-(i['Qcpu']/i['Qmoves'])/(i['Bcpu']/i['Bmoves']),nn_saving=1-(i['Qnn']/i['Qmoves'])/(i['Bnn']/i['Bmoves']),wall_saving=1-(i['Qwall']/i['Qmoves'])/(i['Bwall']/i['Bmoves']),visits=i['Qvisits']/i['Qmoves'],cert_rate=i['Qcert']/i['Qmoves'],extra=i['Qextra']/i['Qmoves'],front_rate=i['Qfront']/i['Qmoves'])
def compare(a,b):
 return dict(score_delta=a['score']-b['score'],cpu_ratio=a['cpu']/b['cpu'],wall_ratio=a['wall']/b['wall'],nn_ratio=a['nn']/b['nn'],cpu_game_ratio=a['cpu_game']/b['cpu_game'],wall_game_ratio=a['wall_game']/b['wall_game'],nn_game_ratio=a['nn_game']/b['nn_game'],visits_delta=a['visits']-b['visits'])
def interval(x):
 s=np.sort(x);return [float(s[399]),float(s[7599])]
def verdict(p,ci):
 return dict(cpu_equiv=ci['cpu_ratio'][0]>=.9 and ci['cpu_ratio'][1]<=1.1,wall_equiv=ci['wall_ratio'][0]>=.9 and ci['wall_ratio'][1]<=1.1,score_superior=ci['score_delta'][0]>0)
def run(mode):
 rr=[]
 for m in (PANELS if mode=='ALL' else (mode,)):
  for r in rows(m):rr.append(dict(r,panel=m))
 pl=read(D/'PLAN.json');ids=sorted({r['id'] for r in rr});ii={m:i for i,m in enumerate(ids)};d=np.zeros((len(ids),len(ARMS),len(KEYS)),dtype=np.int64);cells=C.defaultdict(list)
 for j in ids:
  z=pl['jobs'][j];cells[z['panel'],z['geometry']].append(ii[j])
 for r in rr:
  assert set(r['arms'])==set(ARMS)
  for k,arm in enumerate(ARMS):d[ii[r['id']],k]+=np.array([r['arms'][arm].get(x,0) for x in KEYS],dtype=np.int64)
 for j in ids:
  assert (d[ii[j],:,1]==(14 if pl['jobs'][j]['panel']=='MAIN' else 6)).all()
 rng=np.random.default_rng(202611297600+('MAIN','ARCHIVE','NOVEL','TRANSFER','ALL').index(mode))
 ix=np.concatenate([rng.choice(v,(8000,len(v)),replace=True) for k,v in sorted(cells.items())],axis=1)
 p=calc(d.sum(0));
 with np.errstate(divide='ignore',invalid='ignore'):bs=calc(d[ix].sum(1))
 arms={}
 for i,k in enumerate(ARMS):arms[k]=dict(point={n:float(v[i]) for n,v in p.items()},counts={n:int(v) for n,v in zip(KEYS,d.sum(0)[i])})
 pairs=[('AD','U8'),('AD','UM'),('AD','BO'),('UM','U8'),('BO','U8'),('C0','U8'),('AD','C0')]
 out={}
 for a,b in pairs:
  i,j=ARMS.index(a),ARMS.index(b);x=compare({k:v[i] for k,v in p.items()},{k:v[j] for k,v in p.items()});
  with np.errstate(divide='ignore',invalid='ignore'):y=compare({k:v[:,i] for k,v in bs.items()},{k:v[:,j] for k,v in bs.items()})
  x={k:float(v) for k,v in x.items()};undefined={k:int(np.count_nonzero(~np.isfinite(v))) for k,v in y.items() if not np.isfinite(v).all()};ci={k:None if k in undefined else interval(v) for k,v in y.items()};assert all(ci[k] is not None for k in ('cpu_ratio','wall_ratio','score_delta'));g=verdict(x,ci)
  out[a+'-'+b]=dict(point=x,ci90=ci,lower95_score=ci['score_delta'][0],gates=g,benefit=all(g.values()),undefined_bootstrap=undefined)
 # Exact integer/Fraction independent replay on identical selected families for primary comparison.
 i,j=ARMS.index('AD'),ARMS.index('U8');v=d.tolist();vv={k:[] for k in ('score_delta','cpu_ratio','wall_ratio','cpu_game_ratio','wall_game_ratio')}
 for sel in ix.tolist():
  a,b=[[sum(v[k][t][z] for k in sel) for z in range(10)] for t in (i,j)]
  vv['score_delta'].append(float(F(a[0],2*a[1])-F(b[0],2*b[1])))
  vv['cpu_ratio'].append(float(F(a[4]*b[3],b[4]*a[3])))
  vv['wall_ratio'].append(float(F(a[5]*b[3],b[5]*a[3])))
  vv['cpu_game_ratio'].append(float(F(a[4]*b[1],b[4]*a[1])))
  vv['wall_game_ratio'].append(float(F(a[5]*b[1],b[5]*a[1])))
 for k,x in vv.items():assert max(abs(a-b) for a,b in zip(interval(x),out['AD-U8']['ci90'][k]))<1e-12
 z=dict(mode=mode,arms=arms,contrasts=out,episodes=len(rr),families=len(ids),bootstrap_reps=8000,independent_fraction_replay=True,scope='paired family-stratified 90% intervals for CPU/wall rate equivalence and 95% one-sided score lower bound; no multiplicity-adjusted global claim')
 (T/(mode+'_SUMMARY.json')).write_text(json.dumps(z,sort_keys=True,indent=2,allow_nan=False)+'\n')
 print(mode,[(k,round(v['point']['score'],6),round(v['point']['cpu']/1e6,4),round(v['point']['wall']/1e6,4)) for k,v in arms.items()])
 for k,v in out.items():print(k, {n:round(x,6) for n,x in v['point'].items()}, {n:[round(a,6) for a in x] for n,x in v['ci90'].items() if n in ('score_delta','cpu_ratio','wall_ratio')},v['gates'])
if __name__=='__main__':run(sys.argv[1])
