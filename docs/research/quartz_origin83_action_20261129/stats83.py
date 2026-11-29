from paths83 import D,T,read,sha
from data83 import labels,raw,unique
from fit83 import Fitter,metrics,fixed_results
from policy83 import predict,vector
import collections as C,random,json,math,numpy as np
from scipy.stats import t as student_t
def quant(xs,q):
 x=sorted(xs);i=q*(len(x)-1);j=int(i);return x[j]+(x[min(j+1,len(x)-1)]-x[j])*(i-j)
def ci(xs):return [quant(xs,.025),quant(xs,.975)]
def boot(rs,sp,p,fn,seed):
 jobs=[j for j in p['jobs'] if j['split']==sp];groups={j['id']:[] for j in jobs}
 for r in rs:groups[int(r['family'].split(':')[-1]) if 'family' in r else r['job']['id']].append(r)
 strata=[[j['id'] for j in jobs if (j['geometry'],j['phase'])==k] for k in sorted({(j['geometry'],j['phase']) for j in jobs})]
 rng=random.Random(seed);out=[]
 for _ in range(p['bootstrap_reps']):
  rr=[r for st in strata for jid in rng.choices(st,k=len(st)) for r in groups[jid]]
  if rr:out.append(fn(rr))
 return out
def root(p,m):
 out={}
 for sp in ('TRAIN','CAL','TEST'):
  xs=labels(sp);f=Fitter(xs);res={a:fixed_results(xs,a) for a in p['arms']}
  for a,g in m['grammars'].items():res[a]=[f.predict(g['model'],r,g['spec']) for r in xs]
  ms={a:metrics(xs,z) for a,z in res.items()}
  for a,z in m['aliases'].items():ms[a]=ms[z];res[a]=res[z]
  for a in ('C0','U8',m['native_best'],'P_Q',*m['aliases']):
   q=[dict(r,metric=z) for r,z in zip(xs,res[a])]
   def stat(rr):
    z=[r['metric'] for r in rr];n=len(z);return [sum(x[k] for x in z)/n for k in ('d','f','net','sensitivity')]
   bs=boot(q,sp,p,stat,p['bootstrap_seed']);ms[a]=dict(ms[a],gain_ci95=ci([v[0] for v in bs]),future_ci95=ci([v[1] for v in bs]),net_ci95=ci([v[2] for v in bs]),sensitivity_ci95=ci([v[3] for v in bs]))
  nalt=sum(len(r['labels']) for r in xs);oracles=[];ev=C.Counter()
  for r in xs:
   vs=[0.]
   for z in r['labels'].values():
    d,f0=z['z'];vs.append(d-.01*f0);ev['positive_payoff']+=d>0;ev['negative_payoff']+=d<0;ev['zero_payoff_cost_saving']+=d==0 and f0<0;ev['positive_free_net']+=d-.01*f0>0
   oracles.append(max(vs))
  # Model-internal Student-t predictive intervals, not calibrated safety.
  mod=m['grammars']['G00']['model'];sc=np.asarray(mod['scale']);sig=np.asarray(mod['Sigma'])*np.outer(sc,sc);df=4+mod['weight']
  diag=[]
  for stage in (0,1):
   residual=[];covers=[];log=[]
   for r in xs:
    for z in r['labels'].values():
     mu,cov=predict(mod,vector(z['features'][stage],mod['groups']));y=np.asarray(z['z']);delta=y-mu;cov=np.asarray(cov)+sig
     scale=cov*(df-2)/df;q=student_t.ppf(.975,df);covers.append(np.abs(delta)<=q*np.sqrt(np.diag(scale)))
     d2=float(delta@np.linalg.solve(scale,delta));ld=np.linalg.slogdet(scale)[1]
     log.append(math.lgamma((df+2)/2)-math.lgamma(df/2)-math.log(df*math.pi)-ld/2-(df+2)/2*math.log1p(d2/df))
     residual.append(np.abs(delta))
   diag.append(dict(view=stage,n=len(log),mae=np.mean(residual,axis=0).tolist(),coverage=np.mean(covers,axis=0).tolist(),mean_log_predictive=float(np.mean(log))))
  out[sp]=dict(n=len(xs),unique_nonanchor=nalt,unique_keys=unique(xs)[1],duplicate_keys=unique(xs)[2],events=dict(ev),oracle_positive=sum(v>0 for v in oracles),oracle_mean=float(np.mean(oracles)),metrics=ms,predictive=diag)
  print(sp,len(xs),'actions',nalt,'events',dict(ev),'oracle',out[sp]['oracle_positive'],out[sp]['oracle_mean'],'predictive',diag,flush=True)
  for a in ('C0','U8',m['native_best'],'P_Q',*m['aliases']):print(sp,a,ms[a],flush=True)
 return out
def arena(p,m):
 l=read(T/'ARENA_LOCK.json');assert l['model']==sha(D/'MODEL83.json') and l['plan']==sha(D/'PLAN83.json')
 rs=[];ct=C.Counter();seen=set()
 for f in l['files']:
  assert sha(T/f['file'])==f['sha256'];part=C.Counter()
  for ep in raw(T/f['file']):
   g=ep['C0'];k=(g['job']['id'],g['seed'],g['color']);assert k not in seen;seen.add(k)
   row=dict(job=g['job'],seed=g['seed'],color=g['color'],arms={})
   for a,x in ep.items():
    q=[r for r in x['rows'] if r['arm']=='Q'];bs=[r for r in x['rows'] if r['arm']=='B']
    row['arms'][a]=dict(score=x['score2']/2,moves=len(q),nn=sum(r['actual_nn'] for r in q),cpu=sum(r['cpu_ns'] for r in q),wall=sum(r['wall_ns'] for r in q),history=x['history'],buy=sum(r.get('voc83',{}).get('physical_extra',0)>0 for r in q),changed=sum(r.get('voc83',{}).get('changed',False) for r in q),extra=sum(r.get('voc83',{}).get('physical_extra',0) for r in q))
    part['games']+=1;part['moves']+=len(x['rows']);part['physical']+=x['actual_nn']
   rs.append(row);part['episodes']+=1
  assert all(part[k]==f['counts'][k] for k in part);ct.update(part)
 assert all(ct[k]==l['counts'][k] for k in ct)
 def met(rr,a):
  xx=[r['arms'][a] for r in rr];n=len(xx);s=lambda k:sum(x[k] for x in xx)
  return dict(games=n,wins=sum(x['score']==1 for x in xx),draws=sum(x['score']==.5 for x in xx),score=s('score')/n,nn_move=s('nn')/s('moves'),nn_game=s('nn')/n,moves_game=s('moves')/n,cpu_ms_game=s('cpu')/n/1e6,wall_ms_game=s('wall')/n/1e6,buy=s('buy'),changed=s('changed'),extra=s('extra'))
 ms={a:met(rs,a) for a in m['arena_arms']}
 def comp(rr):
  xx={a:met(rr,a) for a in m['arena_arms']}
  return {(a,b):[xx[a]['score']-xx[b]['score'],1-xx[a]['nn_game']/xx[b]['nn_game'],1-xx[a]['nn_move']/xx[b]['nn_move'],1-xx[a]['cpu_ms_game']/xx[b]['cpu_ms_game']] for a in xx for b in ('C0','U8') if a!=b}
 bs=boot(rs,'ARENA',p,comp,p['bootstrap_seed']+1);obs=comp(rs);pairs={}
 for (a,b),v in obs.items():
  pairs[a+'_vs_'+b]=dict(delta=v[0],ci95=ci([r[(a,b)][0] for r in bs]),one_sided95=quant([r[(a,b)][0] for r in bs],.05),nn_game_saving=v[1],nn_game_saving_ci95=ci([r[(a,b)][1] for r in bs]),nn_move_saving=v[2],nn_move_saving_ci95=ci([r[(a,b)][2] for r in bs]),cpu_game_saving=v[3],cpu_game_saving_ci95=ci([r[(a,b)][3] for r in bs]),history_diff=sum(r['arms'][a]['history']!=r['arms'][b]['history'] for r in rs),outcome_diff=sum(r['arms'][a]['score']!=r['arms'][b]['score'] for r in rs))
 for a,x in ms.items():print('ARENA',a,x,'vs C0',pairs.get(a+'_vs_C0'),flush=True)
 print('SELECT_vs_U8',pairs['SELECT_vs_U8'],flush=True)
 return dict(counts=dict(ct),arms=ms,paired=pairs)
def main():
 p=read(D/'PLAN83.json');m=read(D/'MODEL83.json');z=dict(plan=sha(D/'PLAN83.json'),model=sha(D/'MODEL83.json'),root=root(p,m),arena=arena(p,m))
 (D/'STATS83.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
