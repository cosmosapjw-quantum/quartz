"""Posthoc diagnostic only: family influence and matched readout contrasts."""
from plan79 import D,read,sha
from fit79 import rows,metrics
import collections,json,statistics
def sign(x):return int(x>1e-12)-int(x<-1e-12)
def main():
 p=read(D/'PLAN79.json');out={}
 for sp in ('TRAIN','CAL','TEST'):
  xs=rows(sp,D);arms=p['arms'];families=sorted({r['job']['id'] for r in xs});loo={}
  for f in families:
   rr=[r for r in xs if r['job']['id']!=f]
   z={a:metrics(rr,[a]*4)['gain'] for a in arms}
   loo[str(f)]=dict(remaining=len(rr),positive=sum(v>1e-12 for v in z.values()),U8=z['U8'],M79_1=z['M79_1'],all_program_gain=z)
  maxf=max(families,key=lambda f:metrics([r for r in xs if r['job']['id']==f],['U8']*4)['gain'])
  stat=collections.defaultdict(list);flips=collections.Counter();n=0
  for r in xs:
   base=r['arms']['C0']['chosen'];b=r['reference'][str(base)]
   for a,x in r['reference'].items():
    if int(a)==base:continue
    n+=1
    d={(mode,k,i):x[mode]['values'][i][k]-b[mode]['values'][i][k] for mode in ('PUCT','BAL') for k in ('leader','weighted','maximum') for i in range(2)}
    for mode in ('PUCT','BAL'):
     for k in ('leader','weighted','maximum'):
      v,w=d[mode,k,0],d[mode,k,1]
      flips[f'{mode}/{k}/depth_opposite']+=sign(v)*sign(w)<0
      stat[f'{mode}/{k}/depth_abs_diff'].append(abs(v-w))
    for k in ('leader','weighted','maximum'):
     v,w=d['PUCT',k,1],d['BAL',k,1]
     flips[f'{k}/same_readout_cross_method_opposite']+=sign(v)*sign(w)<0
     stat[f'{k}/same_readout_cross_method_abs_diff'].append(abs(v-w))
    for mode in ('PUCT','BAL'):
     v,w=d[mode,'leader',1],d[mode,'maximum',1]
     flips[f'{mode}/leader_vs_max_opposite']+=sign(v)*sign(w)<0
  out[sp]=dict(n_unique_contrasts=n,opposite_sign=dict(flips),mean_abs_diff={k:statistics.fmean(v) for k,v in stat.items()},loo=loo,max_U8_family=maxf,full_U8=metrics(xs,['U8']*4)['gain'],full_M79_1=metrics(xs,['M79_1']*4)['gain'])
  print(sp,'unique contrasts',n,'flips',dict(flips))
  print(sp,'max U8 family',maxf,'full U8',out[sp]['full_U8'],'omit',loo[str(maxf)]['U8'],'positive programs remaining',loo[str(maxf)]['positive'])
 (D/'SENSITIVITY79.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
