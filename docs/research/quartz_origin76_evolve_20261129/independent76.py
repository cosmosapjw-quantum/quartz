"""Verify selection/cost calibration, all candidate behavior signatures and fresh cohorts."""
from plan76 import D,T,P,ROOT,read,sha,raw,family
from collections import Counter,defaultdict
from fractions import Fraction as F
import json,gzip,hashlib,math
MODES=('G0','G1','G2','CAL','MAIN','ARCHIVE','NOVEL','TRANSFER')
def rows(m):
 with gzip.open(T/(m+'_AUDIT.json.gz'),'rt') as f:x=json.load(f)
 assert x['lock_sha256']==sha(T/(m+'_LOCK.json'));return x['rows']
def stats(rr,k):
 c=Counter()
 for x in rr:c.update(x['arms'][k])
 return dict(score=float(F(c['score2'],2*c['games'])),cpu=float(F(c['Qcpu'],c['Qmoves'])),wall=float(F(c['Qwall'],c['Qmoves'])),nn=float(F(c['Qnn'],c['Qmoves'])),cpu_game=float(F(c['Qcpu'],c['games'])),wall_game=float(F(c['Qwall'],c['games'])),games=c['games'])
def close(x,y):assert abs(x-y)<=1e-12*max(1,abs(x),abs(y)),(x,y)
def main():
 pl=read(D/'PLAN.json');fresh={family(j['opening']) for j in pl['jobs']};assert len(fresh)==52
 for z in pl['prior_locks']:
  f=ROOT/z['path'];assert sha(f)==z['sha256'];p=read(f).get('jobs',[])
  ss={family(j['opening']) for j in p if isinstance(j,dict) and isinstance(j.get('opening'),list) and len(j['opening'])==4 and all(type(a)==int and 0<=a<49 for a in j['opening'])} if isinstance(p,list) else set()
  assert not fresh&ss
 ref=read(D/'REFERENCE.json');assert ref['old_model_sha256']==sha(P/'MODEL.json') and ref['n']==640
 for s in ref['sources']:assert sha(P/(s['panel']+'_LOCK.json'))==s['sha256']
 allp=[];metrics={};genes=Counter();counts=Counter();sigs=defaultdict(list);controls={};tg=defaultdict(list)
 for i in range(3):
  m='G'+str(i);rr=rows(m);q=read(D/('FITNESS'+str(i)+'.json'));p=read(D/('POP'+str(i)+'.json'));assert set(q)=={r['id'] for r in p}
  ks=sorted({(r['seed'],r['color']) for r in rr});assert len(ks)==6
  for r in p:
   g=r['genes'];assert len(g)==len(set(g))<=7 and tuple(g) not in {tuple(v['genes']) for v in allp};allp.append(r);genes.update(g)
   k=r['id'];x=q[k];cases=[]
   for key in ks:
    r0=[v for v in rr if (v['seed'],v['color'])==key];a=stats(r0,k);b=stats(r0,'U8')
    cases.append(a['score']-.30*abs(math.log(a['cpu']/b['cpu']))-.15*abs(math.log(a['wall']/b['wall'])))
   for u,v in zip(cases,x['cases']):close(u,v)
   close(math.fsum(cases)/6,x['mean']);metrics[k]=dict(mean=x['mean'],point=x['point'],genes=g)
   for u,v in stats(rr,k).items():close(v,x['point'][u])
  controls[m]=stats(rr,'U8')
  # Functional identity from real game traces, including actual visits, selected paths and acquired frontier.
  lk=read(T/(m+'_LOCK.json'));ss=defaultdict(list)
  for f in lk['files']:
   path=T/f['file'];assert sha(path)==f['sha256']
   for z in raw(path):
    for a,g in z.items():
     v=[];t=[]
     for r in g['rows']:
      s=r.get('resident76');t.append([r['history'],r['played'],r['actual_nn']])
      if s:
       p=s.get('frontier');v.append([r['history'],r['played'],r['actual_nn'],r['allocation65']['steps'],s['paths'],p['target'] if p else None,p['nodes'] if p else None,p['bound'] if p else None])
      else:v.append([r['history'],r['played'],r['actual_nn'],None])
     key=(g['job']['id'],g['seed'],g['color'])
     ss[a].append((key,v));tg[a].append((key,t))
  for a,x in ss.items():
   h=hashlib.sha256(json.dumps(sorted(x),separators=(',',':')).encode()).hexdigest();sigs[h].append(m+':'+a)
  counts.update(lk['counts'])
 assert len(allp)==28;w=read(D/'WINNER.json');rank=sorted(metrics,key=lambda a:(-metrics[a]['mean'],a));assert w['id']==rank[0] and w['genes']==metrics[rank[0]]['genes']
 cal=read(D/'CALIBRATION.json');rr=rows('CAL');b=stats(rr,'U8')
 for u,v in b.items():close(v,cal['reference'][u])
 for m in ('AD','UM','BO'):
  v=[]
  for t in pl['cal_targets']:
   a=stats(rr,m+str(t));loss=abs(math.log(a['cpu']/b['cpu']))+abs(math.log(a['wall']/b['wall']))
   v.append((loss,t))
  assert min(v)[1]==cal['targets'][m]
 # All locks independently cross-check plan/source/reference/model hashes and heldout configs.
 for m in MODES:
  z=read(T/(m+'_LOCK.json'));assert z['plan']==sha(D/'PLAN.json') and z['reference']==sha(D/'REFERENCE.json') and z['model']==sha(P/'MODEL.json')
  src='games76.py' if m=='G0' else 'games76_v2.py'
  assert z['source']==sha(D/src)
  if m in ('MAIN','ARCHIVE','NOVEL','TRANSFER'):
   for a in ('AD','UM','BO'):assert z['configs'][a]['target']==cal['targets'][a]
   assert z['configs']['AD']['genes']==w['genes'] and z['configs']['UM']['genes']==w['genes'] and not z['configs']['UM']['adaptive']
   assert z['configs']['BO']['genes']==[g for g in w['genes'] if g in ('GAP','SUSC','JSD','GEOM','PREC','LATE','DUAL')]
  for f in z['files']:assert sha(T/f['file'])==f['sha256']
 out=dict(candidate_count=len(allp),gene_counts=dict(genes),unique_behavior_signatures=len(sigs),behavior_groups={k:v for k,v in sigs.items()},duplicated_behavior_groups=[v for v in sigs.values() if len(v)>1],controls=controls,rank=rank,metrics=metrics,fresh_families=len(fresh),prior_locks=len(pl['prior_locks']),winner=w['id'],verified_case_fitness=6*len(allp),calibration_targets=cal['targets'],development_counts=dict(counts),scope='observed behavioral equivalence only, not symbolic equality; all archived candidates retained; independent fitness, winner and time-only calibration arithmetic')
 (T/'INDEPENDENT.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
 print('INDEPENDENT',len(allp),len(sigs),'duplicated_behavior',out['duplicated_behavior_groups'],'winner',w['id'],'genes',dict(genes),'cal',cal['targets'])
if __name__=='__main__':main()
