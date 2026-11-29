"""Frozen TEST and ARENA descriptive and paired family-bootstrap summaries."""
from plan79 import D,T,read,sha
from fit79 import rows,metrics
import gzip,json,random,collections,math,statistics
def quantile(xs,q):
 x=sorted(xs);i=q*(len(x)-1);j=int(i);return x[j]+(x[min(j+1,len(x)-1)]-x[j])*(i-j)
def interval(xs,p=.95):
 return [quantile(xs,(1-p)/2),quantile(xs,(1+p)/2)]
def clusters(records,split,p,fn,seed):
 # resample opening families within geometry, retain all fixed checkpoints and paired arms/colors
 jobs=[j for j in p['jobs'] if j['split']==split]
 group={j['id']:[r for r in records if r['job']['id']==j['id']] for j in jobs}
 strata=[[j['id'] for j in jobs if j['geometry']==g] for g in ('central','whole')]
 rng=random.Random(seed);out=[]
 for _ in range(p['bootstrap_reps']):
  sample=[r for st in strata for jid in rng.choices(st,k=len(st)) for r in group[jid]]
  if sample:out.append(fn(sample))
 return out
def root_summary(p,m):
 from fit79 import target
 out={};maps={a:[a]*4 for a in p['arms']};maps.update({a:m[a]['mapping'] for a in ('GLOBAL','DIRECT','FACTOR')})
 def sign(x):return int(x>1e-12)-int(x<-1e-12)
 def desc(x):return dict(n=len(x),median=statistics.median(x),mean=statistics.fmean(x),min=min(x),max=max(x)) if x else None
 for split in ('TRAIN','CAL','TEST'):
  xs=rows(split);summary={a:metrics(xs,b) for a,b in maps.items()}
  support=collections.defaultdict(list);drift=collections.defaultdict(list);signs=collections.Counter();unique=0
  for r in xs:
   base=r['arms']['C0']['chosen'];q0=r['reference'][str(base)]
   for a,x in r['reference'].items():
    for mode,v in x.items():
     if v['source']=='child_search':
      for t in v['trace']:
       c=t['cap'];support[(mode,c,'leader_n')].append(t['leader_n']);support[(mode,c,'min_n')].append(t['min_n'])
       support[(mode,c,'covered_fraction')].append(sum(n>0 for n in t['n'])/len(t['n']))
      for k in v['values'][0]:drift[(mode,k)].append(abs(v['values'][1][k]-v['values'][0][k]))
    if int(a)==base:continue
    unique+=1
    dd=[[v-b for v,b in zip(target(x,i),target(q0,i))] for i in range(2)]
    signs['PUCT_96_384_opposite']+=sign(dd[0][0])*sign(dd[1][0])<0
    signs['BAL_96_384_opposite']+=sign(dd[0][1])*sign(dd[1][1])<0
    signs['cross_384_opposite']+=sign(dd[1][0])*sign(dd[1][1])<0
    signs['cross_384_disagree']+=sign(dd[1][0])!=sign(dd[1][1])
  signatures={a:tuple((r['arms'][a]['chosen'],r['arms'][a]['decision']['visits'],tuple(tuple(x) for x in r['arms'][a]['result']['resident76']['paths'])) for r in xs) for a in p['arms']}
  eq=collections.defaultdict(list)
  for a,s in signatures.items():eq[s].append(a)
  oracle=[max(x['gain'] for x in r['arms'].values()) for r in xs]
  family={}
  for j in sorted({r['job']['id'] for r in xs}):
   rr=[r for r in xs if r['job']['id']==j]
   family[str(j)]={a:metrics(rr,maps[a])['gain'] for a in ('U8','G0_08','M79_1','GLOBAL','DIRECT','FACTOR')}
  focus=['C0','U8','U12','U16','G0_08','ADD','REVIVE_G0_00','REVIVE_G0_04']+[a for a in p['arms'] if a.startswith('M79_')]+['GLOBAL','DIRECT','FACTOR']
  if split=='TEST':
   for a in focus:
    mm=maps[a]
    bs=clusters(xs,split,p,lambda rr:sum(x['arms'][mm[x['bin']]]['gain'] for x in rr)/len(rr),p['bootstrap_seed'])
    summary[a]['gain_ci95']=interval(bs)
  out[split]=dict(counts=read(T/f'{split}_LOCK.json')['counts'],arms=summary,positive_oracle_states=sum(x>1e-12 for x in oracle),mean_oracle_gain=statistics.fmean(oracle),bin_counts=dict(collections.Counter(r['bin'] for r in xs)),unique_contrasts=unique,contrast_signs=dict(signs),support={'/'.join(map(str,k)):desc(v) for k,v in support.items()},depth_value_change={'/'.join(k):desc(v) for k,v in drift.items()},phenotypes=len(eq),equivalence_classes=list(eq.values()),family_gain=family)
  print(split,'eligible',len(xs),'unique contrasts',unique,'signs',dict(signs),'oracle',out[split]['positive_oracle_states'],out[split]['mean_oracle_gain'],'phenotypes',len(eq),flush=True)
  print(split,'support',out[split]['support'],flush=True)
  for a in focus:
   z=summary[a];print(split,a,'gain',round(z['gain'],6),'leader/bal',round(z['leader_gain'],6),round(z['balanced_gain'],6),'NN',round(z['physical_nn'],3),'changed',z['changed'],'CI',z.get('gain_ci95'),flush=True)
  print(split,'family U8',[(j,round(z['U8'],6)) for j,z in family.items()],flush=True)
 return out
def arena_rows(p,m):
 lock=read(T/'ARENA_LOCK.json')
 assert lock['plan']==sha(D/'PLAN79.json') and lock['model']==sha(D/'MODEL79.json') and lock['runner']==sha(D/'arena79.py') and lock['policy']==sha(D/'policy79.py') and lock['collect']==sha(D/'collect79.py') and lock['binary']==p['binary_sha256']
 seen=set();out=[];total=collections.Counter()
 for ff in lock['files']:
  f=T/ff['file'];assert sha(f)==ff['sha256'];cnt=collections.Counter()
  for line in gzip.open(f,'rt'):
   ep=json.loads(line);assert set(ep)==set(m['arena_arms']);e=ep['C0'];key=(e['job']['id'],e['seed'],e['color']);assert key not in seen;seen.add(key)
   record=dict(job=e['job'],seed=e['seed'],color=e['color'],arms={})
   for a,g in ep.items():
    assert (g['job']['id'],g['seed'],g['color'])==key and g['arm']==a
    q=[x for x in g['rows'] if x['arm']=='Q'];b=[x for x in g['rows'] if x['arm']=='B']
    z=dict(score=g['score2']/2,q_moves=len(q),q_nn=sum(x['actual_nn'] for x in q),q_cpu=sum(x['cpu_ns'] for x in q),q_wall=sum(x['wall_ns'] for x in q),q_active=sum('voc79' in x for x in q),q_buy=sum(x.get('voc79',{}).get('decision',{}).get('visits',4)>4 for x in q),b_moves=len(b),b_nn=sum(x['actual_nn'] for x in b),history=g['history'])
    record['arms'][a]=z;cnt['games']+=1;cnt['moves']+=len(g['rows']);cnt['physical']+=g['actual_nn']
   out.append(record);cnt['episodes']+=1
  assert dict(cnt)==ff['counts'];total.update(cnt)
 assert dict(total)==lock['counts'] and seen=={(j['id'],s,c) for j in p['jobs'] if j['split']=='ARENA' for s in p['seeds'] for c in (-1,1)}
 return out
def game_metric(rs,a):
 z=[r['arms'][a] for r in rs];n=len(z);s=lambda k:sum(x[k] for x in z)
 return dict(games=n,wins=sum(x['score']==1 for x in z),draws=sum(x['score']==.5 for x in z),score=s('score')/n,nn_game=s('q_nn')/n,nn_move=s('q_nn')/s('q_moves'),cpu_ms_game=s('q_cpu')/n/1e6,cpu_ms_move=s('q_cpu')/s('q_moves')/1e6,wall_ms_game=s('q_wall')/n/1e6,wall_ms_move=s('q_wall')/s('q_moves')/1e6,moves=s('q_moves'),active=s('q_active'),buy=s('q_buy'))
def game_summary(p,m):
 rs=arena_rows(p,m);ms={a:game_metric(rs,a) for a in m['arena_arms']};paired={}
 # retain same bootstrap sample for all arms; primary C0 and secondary U8
 def contrasts(rr):
  mm={a:game_metric(rr,a) for a in m['arena_arms']}
  return {(a,b):(mm[a]['score']-mm[b]['score'],mm[a]['nn_game']-mm[b]['nn_game'],mm[a]['cpu_ms_game']-mm[b]['cpu_ms_game'],mm[a]['wall_ms_game']-mm[b]['wall_ms_game']) for a in mm for b in ('C0','U8') if a!=b}
 boot=clusters(rs,'ARENA',p,contrasts,p['bootstrap_seed']+1)
 obs=contrasts(rs)
 for (a,b),z in obs.items():
  x=[r[(a,b)] for r in boot];paired[a+'_vs_'+b]=dict(score_delta=z[0],score_ci95=interval([v[0] for v in x]),nn_game_delta=z[1],nn_game_ci95=interval([v[1] for v in x]),cpu_ms_game_delta=z[2],cpu_ms_game_ci95=interval([v[2] for v in x]),wall_ms_game_delta=z[3],wall_ms_game_ci95=interval([v[3] for v in x]),different_outcome=sum(r['arms'][a]['score']!=r['arms'][b]['score'] for r in rs),different_history=sum(r['arms'][a]['history']!=r['arms'][b]['history'] for r in rs))
 for a,x in ms.items():
  print('ARENA',a,'W/D/N',x['wins'],x['draws'],x['games'],'score',round(x['score'],5),'nn/move',round(x['nn_move'],4),'CPU/game',round(x['cpu_ms_game'],4),'wall/game',round(x['wall_ms_game'],4),'active/buy',x['active'],x['buy'],'vs C0',paired.get(a+'_vs_C0'),flush=True)
 return dict(counts=read(T/'ARENA_LOCK.json')['counts'],arms=ms,paired=paired,seed_scores={str(s):{a:game_metric([r for r in rs if r['seed']==s],a)['score'] for a in ms} for s in p['seeds']})
def main():
 p=read(D/'PLAN79.json');m=read(D/'MODEL79.json');out=dict(plan=sha(D/'PLAN79.json'),model=sha(D/'MODEL79.json'),bootstrap_reps=p['bootstrap_reps'],root=root_summary(p,m),arena=game_summary(p,m))
 (D/'STATS79.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
