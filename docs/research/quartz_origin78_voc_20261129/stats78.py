"""Frozen TEST and ARENA descriptive and paired family-bootstrap summaries."""
from plan78 import D,T,read,sha
from fit78 import rows,metrics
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
 out={}
 maps={a:[a]*4 for a in p['arms']};maps.update({a:m[a]['mapping'] for a in ('VOC_GLOBAL','VOC_CONTEXT')})
 for split in ('TRAIN','CAL','TEST'):
  xs=rows(split);summary={a:metrics(xs,b) for a,b in maps.items()}
  possible=[max(x['gain'] for x in r['arms'].values()) for r in xs]
  signs=collections.Counter()
  signatures={}
  for a in p['arms']:
   signatures[a]=tuple((r['arms'][a]['chosen'],r['arms'][a]['decision']['visits'],tuple(tuple(x) for x in r['arms'][a]['result']['resident76']['paths'])) for r in xs)
  equiv=collections.defaultdict(list)
  for a,s in signatures.items():equiv[s].append(a)
  for r in xs:
   base=r['reference'][str(r['arms']['C0']['chosen'])]['values']
   for a,x in r['arms'].items():
    if a=='C0' or x['chosen']==r['arms']['C0']['chosen']:continue
    y=r['reference'][str(x['chosen'])]['values'];d=[v-b for v,b in zip(y,base)]
    s=tuple(0 if abs(z)<1e-12 else (1 if z>0 else -1) for z in d);signs[str(s)]+=1
  out[split]=dict(counts=read(T/f'{split}_LOCK.json')['counts'],arms=summary,positive_oracle_states=sum(x>1e-12 for x in possible),mean_oracle_gain=sum(possible)/len(xs),bin_counts=dict(collections.Counter(r['bin'] for r in xs)),changed_sign_counts=dict(signs),phenotypes=len(equiv),equivalence_classes=list(equiv.values()))
  if split=='TEST':
   focus=['C0','U8','U12','U16','G0_08','ADD','REVIVE_G0_00','REVIVE_G0_04','M78_0','M78_1','M78_2','M78_3','VOC_GLOBAL','VOC_CONTEXT']
   for a in focus:
    mm=maps[a]
    bs=clusters(xs,split,p,lambda rr:sum(x['arms'][mm[x['bin']]]['gain'] for x in rr)/len(rr),p['bootstrap_seed'])
    summary[a]['gain_ci95']=interval(bs)
  print(split,'eligible',len(xs),'positive oracle',out[split]['positive_oracle_states'],'oracle gain',out[split]['mean_oracle_gain'],'phenotypes',len(equiv),'signs',dict(signs),flush=True)
  for a in ['C0','U8','U12','U16','G0_08','ADD','REVIVE_G0_00','REVIVE_G0_04','M78_0','M78_1','M78_2','M78_3','VOC_GLOBAL','VOC_CONTEXT']:
   z=summary[a];print(split,a,'gain',round(z['gain'],6),'d32/96',round(z['d32'],6),round(z['d96'],6),'nn',round(z['physical_nn'],3),'changed',z['changed'],'pos/neg',z['positive'],z['negative'],'CI',z.get('gain_ci95'),flush=True)
 return out
def arena_rows(p,m):
 lock=read(T/'ARENA_LOCK.json')
 assert lock['plan']==sha(D/'PLAN78.json') and lock['model']==sha(D/'MODEL78.json') and lock['runner']==sha(D/'arena78.py') and lock['policy']==sha(D/'policy78.py') and lock['collect']==sha(D/'collect78.py') and lock['binary']==p['binary_sha256']
 seen=set();out=[];total=collections.Counter()
 for ff in lock['files']:
  f=T/ff['file'];assert sha(f)==ff['sha256'];cnt=collections.Counter()
  for line in gzip.open(f,'rt'):
   ep=json.loads(line);assert set(ep)==set(m['arena_arms']);e=ep['C0'];key=(e['job']['id'],e['seed'],e['color']);assert key not in seen;seen.add(key)
   record=dict(job=e['job'],seed=e['seed'],color=e['color'],arms={})
   for a,g in ep.items():
    assert (g['job']['id'],g['seed'],g['color'])==key and g['arm']==a
    q=[x for x in g['rows'] if x['arm']=='Q'];b=[x for x in g['rows'] if x['arm']=='B']
    z=dict(score=g['score2']/2,q_moves=len(q),q_nn=sum(x['actual_nn'] for x in q),q_cpu=sum(x['cpu_ns'] for x in q),q_wall=sum(x['wall_ns'] for x in q),q_active=sum('voc78' in x for x in q),q_buy=sum(x.get('voc78',{}).get('decision',{}).get('visits',4)>4 for x in q),b_moves=len(b),b_nn=sum(x['actual_nn'] for x in b),history=g['history'])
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
 p=read(D/'PLAN78.json');m=read(D/'MODEL78.json');out=dict(plan=sha(D/'PLAN78.json'),model=sha(D/'MODEL78.json'),bootstrap_reps=p['bootstrap_reps'],root=root_summary(p,m),arena=game_summary(p,m))
 (D/'STATS78.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
