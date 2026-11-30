"""Reproducible Origin94 inference summary; never fits or selects a policy."""
from pathlib import Path
from fractions import Fraction
import json,gzip,hashlib

D=Path(__file__).resolve().parent

def read(n):return json.loads((D/n).read_text())
def sha(n):return hashlib.sha256((D/n).read_bytes()).hexdigest()

def hurdle(split):
 rows=[]
 for f in read(f'RAPFI_{split}_LOCK.json')['files']:
  assert sha(f['file'])==f['sha256']
  with gzip.open(D/f['file'],'rt') as q:
   rows.extend(x['pair'] for x in map(json.loads,q) if x['pair'])
 lam=Fraction(1,500);n=len(rows);changed=[z for z in rows if not z['same']]
 count=len(changed);p=Fraction(count,n)
 gain=sum(Fraction(z['delta'][0])-lam*z['future_delta'] for z in changed)
 m=gain/count if count else None
 root=Fraction(sum(z['root_delta'] for z in rows),n)
 same=sum(Fraction(z['delta'][0])-lam*z['future_delta'] for z in rows if z['same'])
 assert same==0
 net=gain/n-lam*root
 direct=sum(Fraction(z['delta'][0])-lam*z['delta'][1] for z in rows)/n
 assert net==direct
 vals=dict(change_probability=p,conditional_changed_future_net=m,mean_additional_root_calls=root,mean_downstream_net=gain/n,mean_root_price=lam*root,mean_always_probe_net=net)
 return dict(pairs=n,changed=count,values={k:float(v) if v is not None else None for k,v in vals.items()},exact={k:str(v) if v is not None else None for k,v in vals.items()},scope='descriptive natural first-probe paired sample; no IID-binomial or population coverage assertion')

def main():
 n=read('AUDIT94.json');r=read('RAPFI_AUDIT94.json')
 nn_calls=sum(n['datasets'][s]['counts']['physical'] for s in ('HIST','TRAIN'))+sum(n['arenas'][s]['counts']['move_physical'] for s in ('CAL','ARENA'))
 nn_games=sum(n['datasets'][s]['counts']['new_games'] for s in ('HIST','TRAIN'))+sum(n['arenas'][s]['counts']['games'] for s in ('CAL','ARENA'))
 z=dict(decision=dict(small_nn=read('MODEL94.json')['selected'],rapfi=r['selected'],promotion=False,P2='unresolved original A1/noninferiority target'),counts=dict(nn_new_terminal_games=nn_games,rapfi_audited_terminal_games_and_continuations=r['counts']['terminal_games'],terminal_units=nn_games+r['counts']['terminal_games'],reused_nn_source_games=n['datasets']['HIST']['counts']['reused_games'],nn_experiment_calls=nn_calls,rapfi_experiment_calls=r['counts']['nn'],experiment_calls=nn_calls+r['counts']['nn'],nn_dispatch_calls=84,rapfi_smoke_calls=471,metered_experiment_and_smoke_calls=nn_calls+r['counts']['nn']+84+471),nn_stats=n['arenas']['ARENA']['stats'],nn_comparisons=n['arenas']['ARENA']['comparisons'],nn_retention=n['arenas']['ARENA']['retention'],nn_exposure={s:n['datasets'][s]['exposure'] for s in ('HIST','TRAIN')},rapfi_stats=r['stats'],rapfi_comparisons=r['comparisons'],rapfi_hurdle={s:hurdle(s) for s in ('TRAIN','CAL')},sources={f:sha(f) for f in ['AUDIT94.json','RAPFI_AUDIT94.json','CANDIDATES94.json','MODEL94.json','RAPFI_TRAIN_MODEL94.json','RAPFI_MODEL94.json','DIAGNOSTIC94.json','summarize94.py']},inference='family-blocked percentile bootstrap 4000 replicates; marginal exploratory intervals; zero observed contrasts do not establish population equivalence; posterior models separately declared')
 assert z['counts']['terminal_units']==6340 and z['counts']['experiment_calls']==850924
 (D/'SUMMARY94.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
 left=[('Joint net LCB vs GEOM','F01_vs_COMPACT_GEOM'),('Entropic vs GEOM','F03_vs_COMPACT_GEOM'),('Witness rescue vs GEOM','FX1_vs_COMPACT_GEOM'),('GEOM vs KX5','COMPACT_GEOM_vs_KX5')]
 right=[('Learned probe vs Q64','PROBE_LEARN_vs_Q64'),('Always probe vs Q64','PROBE_ALWAYS_vs_Q64'),('Q64 vs Q96','Q64_vs_Q96')]
 for ax,items,key,title in [(axes[0],left,'nn','Small NN: 48 opening families'),(axes[1],right,'rapfi','Rapfi: 24 opening families')]:
  for y,(label,k) in enumerate(items):
   c=z[key+'_comparisons'][k]
   if key=='nn':v,lo,hi=c['point'][3],c['lo'][3],c['hi'][3]
   else:v=c['signed_net_difference'];lo,hi=c['signed_net_ci']
   color='#236942' if v>0 else '#a52f39'
   ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt='o',color=color,capsize=4,lw=1.7)
  ax.set_yticks(range(len(items)),[a for a,b in items]);ax.invert_yaxis();ax.axvline(0,color='#444444',lw=.8)
  ax.set_title(title,fontsize=11);ax.set_xlabel('Signed priced utility difference per game')
  ax.grid(axis='x',alpha=.2)
 fig.suptitle('Origin94 frozen-policy evaluation\nPaired family bootstrap: exploratory marginal 95% intervals',fontsize=12)
 fig.savefig(D/'RESULTS94.png',dpi=180)
 fig.savefig(D/'RESULTS94.svg')
 svg=D/'RESULTS94.svg'
 svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
 plt.close(fig)
 print(json.dumps(dict(counts=z['counts'],hurdle=z['rapfi_hurdle'],decision=z['decision']),sort_keys=True),flush=True)

if __name__=='__main__':main()
