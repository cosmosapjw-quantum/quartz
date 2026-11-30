"""Stage-wise proposal masses; evidence IDs prevent repeated likelihood-like credit.
These are MathHarness proposal priorities, not causal effects or posterior probabilities."""
from pathlib import Path
import json,math,collections,statistics,hashlib,gzip,sys
D=Path(__file__).resolve().parent; P94=D.parent/'quartz_origin94_frg_20261130'
TOKENS=('CORE','FISH','INTERACTION','MEAN','NET_LCB','DIAG_LCB','ENTROPIC','HURDLE','ALL','SHORT')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,z):Path(p).write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
def initial():
 old=read(P94/'CANDIDATES94.json')['weights'];m={t:float(old[t]['multiplicity']) for t in TOKENS if t in old};m['HURDLE']=float(old['WITNESS']['multiplicity']);m['ALL']=m['SHORT']=float(old['MEAN']['multiplicity'])
 return dict(masses=m,evidence=[],prior_sha256=sha(P94/'CANDIDATES94.json'),history=[],scope='proposal association only; historical94 mapping HURDLE<-WITNESS, ALL/SHORT neutral MEAN-scale prior; no causal effect claim')
def bank(state):
 m=state['masses'];z=sum(m.values());N=16384
 f={t:max(1,int(N*m[t]/z)) for t in TOKENS}
 while sum(f.values())<N:
  t=max(TOKENS,key=lambda t:N*m[t]/z-f[t]);f[t]+=1
 while sum(f.values())>N:
  t=max((t for t in TOKENS if f[t]>1),key=lambda t:f[t]-N*m[t]/z);f[t]-=1
 return f
def update(state,eid,credit):
 assert eid not in [x['id'] for x in state['evidence']],eid
 before=dict(state['masses'])
 for t,v in credit.items():
  if t not in before:continue
  n=v['families'];s=v['mean']*n/(n+8)
  state['masses'][t]=before[t]*math.exp(max(-1,min(1,s/.05)))
 state['evidence'].append(dict(id=eid,credits=credit,before=before,after=dict(state['masses'])))
 return state
def stage(state,stage,reason,retro=False):
 assert stage not in [r['stage'] for r in state['history']]
 state['history'].append(dict(stage=stage,evidence_count=len(state['evidence']),mass=dict(state['masses']),multiplicity=bank(state),reason=reason,retrospective=retro))
 state['bank']=bank(state);return state
def arena94_credit():
 # Actual prior cycle fresh arena; its results were not included in the prior94 weights.
 old=read(P94/'CANDIDATES94.json');l=read(P94/'ARENA_LOCK.json')
 groups=collections.defaultdict(lambda:collections.defaultdict(list))
 for f in l['files']:
  p=P94/f['file'];assert sha(p)==f['sha256']
  with gzip.open(p,'rt') as src:
   for ep in map(json.loads,src):
    for a in old['candidates']:
     g=ep[a];groups[tuple(g['job']['family'])][a].append(g['payoff']-.01*g['own_nn'])
 cred={}
 for t in TOKENS:
  k={'HURDLE':'WITNESS'}.get(t,t)
  yes=[a for a,v in old['candidates'].items() if k in (v['spec']['features'],v['spec']['kind'])]
  no=[a for a in old['candidates'] if a not in yes]
  if not yes or not no:continue
  vals=[statistics.mean(statistics.mean(g[a]) for a in yes)-statistics.mean(statistics.mean(g[a]) for a in no) for g in groups.values()]
  cred[t]=dict(mean=statistics.mean(vals),families=len(vals),yes=yes,no=no)
 return sha(P94/'ARENA_LOCK.json'),cred
def main():
 s=initial();eid,credit=arena94_credit();update(s,'origin94_arena:'+eid,credit)
 # These earlier stages preceded the new requirement. Reconstruct availability,
 # not fictitious contemporaneous mutation sampling or publication.
 for t in [f'R{i:02}' for i in range(1,11)]+['C01','C02']:
  stage(s,t,'retrospective carry-forward: no new comparable phenotype outcome in this stage; old94 ARENA assimilated once',True)
 stage(s,'C03','new 492 matched continuation labels now available; no phenotype contrast until grouped fit')
 write(D/'MATHHARNESS95.json',s)
 print('stage C03',s['bank'],'old94 credit',credit)
if __name__=='__main__':main()
