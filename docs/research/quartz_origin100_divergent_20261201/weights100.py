"""Apply frozen prospective evidence once; Gibbs proposal priorities, not strength posteriors."""
from paths100 import *
import math,statistics as st,copy
TAU=.10
def normalize(m):
 assert m and all(math.isfinite(v) and v>0 for v in m.values())
 z=sum(m.values());return {k:v/z for k,v in m.items()}
def bank(m):
 p=normalize(m);out={k:max(1,int(v*16384)) for k,v in p.items()}
 while sum(out.values())<16384:
  k=max(sorted(out),key=lambda x:16384*p[x]-out[x]);out[k]+=1
 while sum(out.values())>16384:
  k=max((x for x in sorted(out) if out[x]>1),key=lambda x:out[x]-16384*p[x]);out[k]-=1
 return out
def step(v,n):return max(-1.,min(1.,n/(n+8)*v/TAU))
def proposal(prior,signals,source,alias=None):
 assert set(prior)==set(signals)
 mass={a:prior[a]*math.exp(step(z['mean'],z['families'])) for a,z in signals.items()}
 return dict(prior=prior,masses=mass,probabilities=normalize(mass),signals=signals,
  evidence=source,aliases=alias or {},temperature=TAU,shrink='n/(n+8)',max_abs_log_step=1,
  scope='next-cycle exploration proposal only; not posterior best probability, model refit or default promotion')
def family_key(r):return json.dumps(r['family'],sort_keys=True,separators=(',',':'))
def main_update(s,a,eid):
 nn=a['lanes']['NN'];rp=a['lanes']['RAPFI'];before=copy.deepcopy(s['masses'])
 pairs={'PAID_ALL':('PAID_PRIOR','COMPACT_GEOM'),'PREDCODING':('PC_ADD','PAID_PRIOR'),'INTERACTION':('PC_JOINT','PC_ADD')}
 credits={}
 for t,(x,y) in pairs.items():
  p={family_key(r):r for r in nn['arms'][x]['per_family']};q={family_key(r):r for r in nn['arms'][y]['per_family']};assert set(p)==set(q) and len(p)==12
  vals=[p[f]['net']-q[f]['net'] for f in sorted(p)]
  credits[t]=dict(families=len(vals),mean=st.mean(vals),family_values=vals,contrast=[x,y],scope='matched phenotype association')
  if t not in s['masses']:s['masses'][t]=before['CORE']
  s['masses'][t]*=math.exp(step(credits[t]['mean'],len(vals)))
 nnarms=['COMPACT_GEOM','SAFE_PRIOR0','PAID_PRIOR','PC_ADD','PC_JOINT']
 base={family_key(r):r for r in nn['arms']['COMPACT_GEOM']['per_family']}
 ns={}
 for arm in nnarms:
  rows=nn['arms'][arm]['per_family'];assert len(rows)==12
  vals=[r['net']-base[family_key(r)]['net'] for r in rows]
  ns[arm]=dict(mean=st.mean(vals),families=12,family_values=vals)
 s['nn100_proposal']=proposal(dict.fromkeys(nnarms,1.),ns,eid)
 # D100 and GUARD99 are duplicated implementations of one policy.
 for fld in ['Y','own_calls','net']:
  x={family_key(r):r[fld] for r in rp['arms']['D100']['per_family']}
  y={family_key(r):r[fld] for r in rp['arms']['GUARD99']['per_family']}
  assert x==y,('D100 alias',fld)
 old=s['rapfi_policy_proposal']['credits']
 prior={'Q64':old['Q64']['mass'],'D100':old['RES_GUARD']['mass'],'BROAD4':old['BROAD4']['mass'],'D50':old['RES_INC']['mass']/2}
 q64={family_key(r):r for r in rp['arms']['Q64']['per_family']};rs={}
 for arm in prior:
  rows=rp['arms'][arm]['per_family'];assert len(rows)==12
  vals=[r['net']-q64[family_key(r)]['net'] for r in rows]
  rs[arm]=dict(mean=st.mean(vals),families=12,family_values=vals)
 s['rapfi100_proposal']=proposal(prior,rs,eid,{'GUARD99':'D100'})
 s['rapfi100_proposal']['prior_mapping']='Q64<-old Q64;D100<-old RES_GUARD;BROAD4<-old BROAD4;D50<-0.5 old RES_INC. Original table preserved.'
 s['evidence'].append(dict(id=eid,credits=credits,before=before,after=copy.deepcopy(s['masses']),
  prior_new_tokens={t:before['CORE'] for t in ('PAID_ALL','PREDCODING')},
  scope='One fresh evidence unit; policy proposals and operator associations are different projections, not repeated independent likelihoods.'))
 s['bank']=bank(s['masses'])
 return credits
def multi_update(s,a,eid):
 out={}
 for lane,z in a['lanes'].items():
  assert z['endpoints_same_paths_and_calls']==2*len(z['arms']['D100']['families'])
  old=s['multigame_resident_proposal']['lanes'].get(lane)
  if old:
   old=old['credits'];prior={'PL32':old['STOP']['mass'],'D100':old['RES_GUARD']['mass'],'D50':old['RES_INC']['mass'],'BROAD4':old['BROAD']['mass']}
  else:prior=dict.fromkeys(['PL32','D100','D50','BROAD4'],1.)
  sig={}
  for arm in prior:
   rows=z['arms'][arm]['families'];n=len(rows);assert n in (2,4)
   low=st.mean(r['net_delta_low'] for r in rows);high=st.mean(r['net_delta_high'] for r in rows);assert low<=high+1e-12
   v=low if low>0 else high if high<0 else 0.
   sig[arm]=dict(mean=v,families=n,mean_interval=[low,high],signal_rule='closest endpoint to zero, or zero if unresolved sign',censor_included=True)
  out[lane]=proposal(prior,sig,eid,{'GUARD99':'D100'})
 s['multigame100_proposal']=dict(evidence=eid,lanes=out,scope='separate game/size/evaluator; all planned families including censor bounds, no complete-case selection')
 s['evidence'].append(dict(id=eid,credits={},before=copy.deepcopy(s['masses']),after=copy.deepcopy(s['masses']),lane_signals={l:z['signals'] for l,z in out.items()},
  scope='game-specific proposal evidence only; no pooled gene evidence or duplicate D100/GUARD likelihood'))
 return out
def main():
 wp=D/'MATHHARNESS100.json';s=read(wp);assert s['history'][-1]['stage']=='100:C06'
 a=read(D/'MAIN_ANALYSIS100.json');m=read(D/'MULTIAUDIT100.json')
 lock=read(D/'ARENA_LOCK100.json');assert lock['counts']['games']==528 and m['total_games']==242
 for f in lock['files']:assert sha(RUN/f['file'])==f['sha256']
 eid='100:fresh_main:'+sha(D/'ARENA_LOCK100.json');mid='100:fresh_multi:'+sha(D/'MULTILOCK100.json')
 prior=copy.deepcopy(s);assert eid not in s['origin100_updates'] and mid not in s['origin100_updates']
 c=main_update(s,a,eid);ml=multi_update(s,m,mid);s['origin100_updates']+=[eid,mid]
 s['bank']=bank(s['masses'])
 result=dict(plan=sha(D/'WEIGHT_UPDATE_PLAN100.md'),code=sha(Path(__file__)),
  inputs={f:sha(D/f) for f in ['MAIN_ANALYSIS100.json','MULTIAUDIT100.json','ARENA_LOCK100.json','MULTILOCK100.json']},
  prior_weights_sha256=sha(wp),new_evidence=[eid,mid],operator_credits=c,old_bank=prior['bank'],new_bank=s['bank'],
  nn=s['nn100_proposal'],rapfi=s['rapfi100_proposal'],multigame=s['multigame100_proposal'],
  model_unchanged=sha(D/'NN_MODELS100.json'),scope='prospective evidence assimilated once; no retraining or policy promotion')
 assert sum(s['bank'].values())==16384 and set(prior['bank'])<=set(s['bank'])
 tmp=wp.with_suffix('.json.tmp');write(tmp,s);tmp.replace(wp);write(D/'WEIGHT_UPDATE100.json',result)
 print('WEIGHT_UPDATE100',s['bank'])
if __name__=='__main__':main()
