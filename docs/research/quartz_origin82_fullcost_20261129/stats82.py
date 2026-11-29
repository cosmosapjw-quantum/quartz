from paths82 import D,T,read,sha
from data82 import labels,raw,historical
from fit82 import evaluate,NAMES
from policy82 import PREFIX,accept
import collections as C,random,json,statistics,math
def quant(xs,q):
 x=sorted(xs);i=q*(len(x)-1);j=int(i);return x[j]+(x[min(j+1,len(x)-1)]-x[j])*(i-j)
def ci(xs):return [quant(xs,.025),quant(xs,.975)]
def boot(rs,sp,p,fn,seed):
 jobs=[j for j in p['jobs'] if j['split']==sp];groups={j['id']:[] for j in jobs}
 for r in rs:groups[int(r['family'].split(':')[-1]) if 'family' in r else r['job']['id']].append(r)
 strata=[[j['id'] for j in jobs if (j['geometry'],j['phase'])==k] for k in sorted({(j['geometry'],j['phase']) for j in jobs})]
 rng=random.Random(seed);out=[]
 for _ in range(p['bootstrap_reps']):
  sample=[r for st in strata for jid in rng.choices(st,k=len(st)) for r in groups[jid]]
  if sample:out.append(fn(sample))
 return out
def mval(r,a,m):
 b=r['bin'];g=m[a]['mapping'][b] if a in NAMES else a;z=r['arms'][g]
 use=accept(m[a],b,g,z[0]) if a in NAMES else z[0]!=0
 return (z[1][0] if use else 0,z[2][0] if use else 0,z[3])
def roots(p,m):
 out={}
 for sp in ('TRAIN','CAL','TEST'):
  xs=labels(sp);ms={a:evaluate(xs,m[a]) if a in NAMES else evaluate(xs,{},a) for a in [*p['arms'],*NAMES]}
  ev=C.Counter();oracle=[]
  for r in xs:
   vals=[]
   for a,z in r['arms'].items():
    y,d,f,c=z
    if y:ev['changed_programs']+=1
    if d[0]==0 and f[0]+c<0:ev['same_payoff_cost_saving_programs']+=1
    v=d[0]-.01*(f[0]+c);vals.append(v)
    ev['positive_net_programs']+=v>1e-12
   oracle.append(max(vals))
  for a in ('C0','U8','M81_5',*PREFIX,m['mutation_selected'],*NAMES):
   def f(rr):
    v=[mval(r,a,m) for r in rr];n=len(v);return (sum(x[0] for x in v)/n,sum(x[1]+x[2] for x in v)/n,sum(x[0]-.01*(x[1]+x[2]) for x in v)/n)
   bs=boot(xs,sp,p,f,p['bootstrap_seed']);ms[a]['gain_ci95']=ci([v[0] for v in bs]);ms[a]['cost_ci95']=ci([v[1] for v in bs]);ms[a]['net_ci95']=ci([v[2] for v in bs])
  # Unique root/action interventions are distinct from program multiplicity. Cost may vary by program.
  out[sp]=dict(n=len(xs),bins=dict(C.Counter(r['bin'] for r in xs)),metrics=ms,events=dict(ev),oracle_positive=sum(v>1e-12 for v in oracle),oracle_mean=statistics.fmean(oracle))
  print(sp,'n',len(xs),'events',dict(ev),'oracle',out[sp]['oracle_positive'],out[sp]['oracle_mean'],flush=True)
  for a in ('U8','M81_5',*PREFIX,m['mutation_selected'],*NAMES):print(sp,a,ms[a],flush=True)
 return out
def arena(p,m):
 l=read(T/'ARENA_LOCK.json');assert l['model']==sha(D/'MODEL82.json') and l['plan']==sha(D/'PLAN82.json')
 rs=[];ct=C.Counter();seen=set()
 for f in l['files']:
  assert sha(T/f['file'])==f['sha256'];part=C.Counter()
  for ep in raw(T/f['file']):
   g=ep['C0'];key=(g['job']['id'],g['seed'],g['color']);assert key not in seen;seen.add(key)
   row=dict(job=g['job'],seed=g['seed'],color=g['color'],arms={})
   for a,x in ep.items():
    q=[r for r in x['rows'] if r['arm']=='Q'];bs=[r for r in x['rows'] if r['arm']=='B']
    row['arms'][a]=dict(score=x['score2']/2,moves=len(q),nn=sum(r['actual_nn'] for r in q),cpu=sum(r['cpu_ns'] for r in q),wall=sum(r['wall_ns'] for r in q),bnn=sum(r['actual_nn'] for r in bs),bmoves=len(bs),history=x['history'],buy=sum(r.get('voc82',{}).get('decision',{}).get('visits',4)>4 for r in q),proposals=sum(r.get('voc82',{}).get('evidence',0)!=0 for r in q),accept=sum(r.get('voc82',{}).get('accepted',False) for r in q))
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
  return {(a,b):[xx[a]['score']-xx[b]['score'],xx[a]['nn_game']-xx[b]['nn_game'],1-xx[a]['nn_move']/xx[b]['nn_move']] for a in xx for b in ('C0','U8') if a!=b}
 bs=boot(rs,'ARENA',p,comp,p['bootstrap_seed']+1);obs=comp(rs);pairs={}
 for (a,b),v in obs.items():
  pairs[a+'_vs_'+b]=dict(delta=v[0],ci95=ci([r[(a,b)][0] for r in bs]),one_sided95=quant([r[(a,b)][0] for r in bs],.05),nn_game_delta=v[1],nn_game_delta_ci95=ci([r[(a,b)][1] for r in bs]),nn_move_saving=v[2],nn_move_saving_ci95=ci([r[(a,b)][2] for r in bs]),history_diff=sum(r['arms'][a]['history']!=r['arms'][b]['history'] for r in rs))
 for a,x in ms.items():print('ARENA',a,x,'vs C0',pairs.get(a+'_vs_C0'),flush=True)
 return dict(counts=dict(ct),arms=ms,paired=pairs)
def main():
 p=read(D/'PLAN82.json');m=read(D/'MODEL82.json');z=dict(plan=sha(D/'PLAN82.json'),model=sha(D/'MODEL82.json'),root=roots(p,m),arena=arena(p,m))
 (D/'STATS82.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
