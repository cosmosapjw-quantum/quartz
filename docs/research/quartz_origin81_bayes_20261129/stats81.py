from plan81 import D,T,read,sha
from data81 import rows,raw
from fit81 import describe,NAMES
from policy81 import decide_accept
import collections,random,json,statistics,math
def quant(xs,q):
 x=sorted(xs);i=q*(len(x)-1);j=int(i);return x[j]+(x[min(j+1,len(x)-1)]-x[j])*(i-j)
def ci(xs):return [quant(xs,.025),quant(xs,.975)]
def boot(rs,sp,p,fn,seed):
 jobs=[j for j in p['jobs'] if j['split']==sp];groups={j['id']:[] for j in jobs}
 for r in rs:groups[r['job']['id']].append(r)
 strata=[[j['id'] for j in jobs if (j['geometry'],j['phase'])==k] for k in sorted({(j['geometry'],j['phase']) for j in jobs})]
 rng=random.Random(seed);out=[]
 for _ in range(p['bootstrap_reps']):
  sample=[r for st in strata for jid in rng.choices(st,k=len(st)) for r in groups[jid]]
  if sample:out.append(fn(sample))
 return out
def spec(name,m):
 if name in NAMES:return name,m[name]['mapping']
 if name=='GATE_U8':return 'MEAN',['U8']*4
 if name=='GATE_F111':return 'MEAN',['F111']*4
 return 'PRE',[name]*4
def value(r,name,m,k=0):
 mode,mapping=spec(name,m);b=r['bin'];arm=mapping[b];z=r['arms'][arm]
 return z['delta'][k] if decide_accept(m,mode,b,arm,z['evidence']) else 0
def root(p,m):
 allnames=list(p['arms'])+list(NAMES)+['GATE_U8','GATE_F111'];out={}
 for sp in ('TRAIN','CAL','TEST'):
  xs=rows(sp);metrics={a:describe(xs,*((lambda k,v:(k,m,v))(*spec(a,m)))) for a in allnames}
  # Exact fixed-cap factorial average marginal effects, all paired same roots.
  fx={}
  for i,k in enumerate(('FISH','RESID','RETAIN')):
   pairs=[('F'+''.join(str(j) for j in q),'F'+''.join(str(j if t!=i else 1) for t,j in enumerate(q))) for q in __import__('itertools').product((0,1),repeat=3) if q[i]==0]
   def effect(rs):return sum(sum(r['arms'][b]['delta'][0]-r['arms'][a]['delta'][0] for a,b in pairs)/4 for r in rs)/len(rs)
   fx[k]=dict(effect=effect(xs),ci95=ci(boot(xs,sp,p,effect,p['bootstrap_seed'])),changed_pairs=sum(r['arms'][a]['chosen']!=r['arms'][b]['chosen'] for r in xs for a,b in pairs),positive_pairs=sum(r['arms'][b]['delta'][0]>r['arms'][a]['delta'][0] for r in xs for a,b in pairs),negative_pairs=sum(r['arms'][b]['delta'][0]<r['arms'][a]['delta'][0] for r in xs for a,b in pairs),comparisons=4*len(xs))
  for a in ('C0','U8','M80_1','F000','F110','F111',m['mutation_selected'],'PRE','MEAN','RISK','GATE_U8','GATE_F111'):
   vals=boot(xs,sp,p,lambda rr:sum(value(r,a,m) for r in rr)/len(rr),p['bootstrap_seed']);metrics[a]['gain_ci95']=ci(vals)
  oracle=[max(x['delta'][0] for x in r['arms'].values()) for r in xs]
  events=collections.Counter()
  for r in xs:
   a=r['arms']['C0']['chosen'];v0=r['continuations'][str(a)]['C0']['payoff']
   for b,q in r['continuations'].items():
    if int(b)==a:continue
    d=q['C0']['payoff']-v0
    events['unique_alternatives']+=1;events['positive']+=d>0;events['negative']+=d<0;events['zero']+=d==0
  # Predictive calibration for observed nonzero evidence, family clusters descriptive.
  calibration={}
  for a in ('U8','F111','M80_1','G0_03'):
   q=[]
   for r in xs:
    z=r['arms'][a];y=z['evidence']
    if not y:continue
    po=m['posterior'][r['bin']][a]['alpha'][y];A=sum(po);prob=[x/A for x in po];d=z['delta'][0]
    q.append((prob,d))
   if q:calibration[a]=dict(n=len(q),mean_pred=sum(sum(v*x for v,x in zip((-2,-1,0,1,2),pp)) for pp,d in q)/len(q),mean_actual=sum(d for pp,d in q)/len(q),brier=sum(sum((v-int(i==d+2))**2 for i,v in enumerate(pp)) for pp,d in q)/len(q),nll=-sum(math.log(pp[d+2]) for pp,d in q)/len(q))
  out[sp]=dict(n=len(xs),bins=dict(collections.Counter(r['bin'] for r in xs)),metrics=metrics,factorial=fx,events=dict(events),oracle_positive=sum(x>0 for x in oracle),oracle_mean=statistics.fmean(oracle),calibration=calibration)
  print(sp,'n',len(xs),'events',dict(events),'oracle',out[sp]['oracle_positive'],out[sp]['oracle_mean'],'factorial',fx,flush=True)
  for a in ('U8','M80_1','F000','F110','F111',m['mutation_selected'],'PRE','MEAN','RISK','GATE_U8','GATE_F111'):print(sp,a,metrics[a],flush=True)
 return out
def arena(p,m):
 l=read(T/'ARENA_LOCK.json');assert l['plan']==sha(D/'PLAN81.json') and l['model']==sha(D/'MODEL81.json')
 rs=[];seen=set();ct=collections.Counter()
 for f in l['files']:
  assert sha(T/f['file'])==f['sha256'];part=collections.Counter()
  for ep in raw(T/f['file']):
   g=ep['C0'];key=(g['job']['id'],g['seed'],g['color']);assert key not in seen;seen.add(key)
   row=dict(job=g['job'],seed=g['seed'],color=g['color'],arms={})
   for a,x in ep.items():
    q=[r for r in x['rows'] if r['arm']=='Q'];bs=[r for r in x['rows'] if r['arm']=='B']
    row['arms'][a]=dict(score=x['score2']/2,moves=len(q),nn=sum(r['actual_nn'] for r in q),cpu=sum(r['cpu_ns'] for r in q),wall=sum(r['wall_ns'] for r in q),bnn=sum(r['actual_nn'] for r in bs),bmoves=len(bs),history=x['history'],buy=sum(r.get('voc81',{}).get('decision',{}).get('visits',4)>4 for r in q),proposals=sum(r.get('voc81',{}).get('evidence',0)!=0 for r in q),accept=sum(r.get('voc81',{}).get('accepted',False) for r in q))
    part['games']+=1;part['moves']+=len(x['rows']);part['physical']+=x['actual_nn']
   rs.append(row);part['episodes']+=1
  assert dict(part)==f['counts'];ct.update(part)
 assert dict(ct)==l['counts']
 def met(rr,a):
  xx=[r['arms'][a] for r in rr];n=len(xx);s=lambda k:sum(x[k] for x in xx)
  return dict(games=n,wins=sum(x['score']==1 for x in xx),draws=sum(x['score']==.5 for x in xx),score=s('score')/n,nn_move=s('nn')/s('moves'),nn_game=s('nn')/n,cpu_ms_game=s('cpu')/n/1e6,wall_ms_game=s('wall')/n/1e6,buy=s('buy'),proposals=s('proposals'),accept=s('accept'))
 ms={a:met(rs,a) for a in m['arena_arms']}
 def comp(rr):
  xx={a:met(rr,a) for a in m['arena_arms']}
  return {(a,b):xx[a]['score']-xx[b]['score'] for a in xx for b in ('C0','U8') if a!=b}
 bs=boot(rs,'ARENA',p,comp,p['bootstrap_seed']+1);obs=comp(rs);pairs={}
 for (a,b),v in obs.items():pairs[a+'_vs_'+b]=dict(delta=v,ci95=ci([r[(a,b)] for r in bs]),one_sided95=quant([r[(a,b)] for r in bs],.05),nn_move_saving=1-ms[a]['nn_move']/ms[b]['nn_move'],history_diff=sum(r['arms'][a]['history']!=r['arms'][b]['history'] for r in rs))
 for a,x in ms.items():print('ARENA',a,x,'vs C0',pairs.get(a+'_vs_C0'),flush=True)
 return dict(counts=dict(ct),arms=ms,paired=pairs)
def main():
 p=read(D/'PLAN81.json');m=read(D/'MODEL81.json');z=dict(plan=sha(D/'PLAN81.json'),model=sha(D/'MODEL81.json'),root=root(p,m),arena=arena(p,m))
 (D/'STATS81.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
