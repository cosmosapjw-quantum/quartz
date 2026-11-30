"""One additional same-context audit: live callbacks, novelty, mutation and weight lineage."""
from paths95 import *
from live95 import load,nn_setup,base_decision,rap_gate
from options95 import Controller
from data95 import lines
from fit95 import BASE,compile_genes,credit
import weights95 as mh
from ga_ops89 import _lexicase,_cross,_mutate
import collections as C,random,statistics,copy,math
def main():
 p,m,rp=load();a=read(D/'AUDIT95.json');f=read(D/'FIT95.json');s=read(D/'MATHHARNESS95.json');l=read(D/'ARENA_LOCK.json')
 assert sha(D/'ARENA_LOCK.json')==a['lock']
 mods=read(D/'ABLATIONS95.json');ctx=nn_setup();ct=C.Counter()
 for z in l['files']:
  path=D/'evidence'/z['file'];assert sha(path)==z['sha256']
  if z['lane'] not in ('NN','RAPFI'):continue
  for g in lines(path):
   for row in g['rows']:
    if z['lane']=='NN' and row.get('trace'):
     model=m['nn'] if row['arm']=='OPTIONS' else mods[row['arm']]
     c=Controller(model,g['seed'],lambda x,y:base_decision(x,y,ctx))
     actual=row['receipt']['prefix87']['trace']
     assert len(actual)==len(row['trace'])
     for snap,t in zip(actual,row['trace']):
      assert c(snap)==(t['go'],t['move'])
     assert c.trace==row['trace'] and c.trace[-1]['move']==row['move']
     ct['nn_live_trace_replays']+=1;ct['nn_paid_snapshots']+=len(actual)
    if z['lane']=='RAPFI' and row['probe'] is not None:
     assert rap_gate(m['rapfi'],row['probe']['prefix'])==row['probe']['buy']
     ct['rapfi_gate_replays']+=1
 assert ct['nn_live_trace_replays']==a['counts']['option_traces'] and ct['rapfi_gate_replays']==a['counts']['rapfi_probes']
 # Recompute recorded evidence sequence from initial mass, not multiply the same evidence again.
 w=mh.initial()
 for e in s['evidence']:
  assert w['masses']==e['before']
  mh.update(w,e['id'],e['credits']);assert w['masses']==e['after']
 assert w['masses']==s['masses'] and mh.bank(w)==s['bank']
 for h in s['history']:
  temp=mh.initial()
  for e in s['evidence'][:h['evidence_count']]:mh.update(temp,e['id'],e['credits'])
  assert h['mass']==temp['masses'] and h['multiplicity']==mh.bank(temp)
 ct['stage_weights_replayed']=len(s['history'])
 # Original weighted mutation recipe: reproduce exact four children from frozen base results.
 names={f'O{i:02}':g for i,g in enumerate(BASE)};base={a:f['cv'][a] for a in names}
 prov=f['mutation_provisional'];tmp=dict(masses=prov['before'].copy(),evidence=[])
 assert credit(base)==prov['credits'];mh.update(tmp,prov['id'],prov['credits'])
 assert tmp['masses']==prov['after'] and mh.bank(tmp)==f['mutation_bank']
 bank=f['mutation_bank'];tokens=[t for t in mh.TOKENS for _ in range(bank[t])]
 fam=sorted(next(iter(base.values()))['family']);pop=list(names.values());sc={i:[base[a]['family'][k] for k in fam] for i,a in enumerate(names)}
 rng=random.Random(202611309505);seen={tuple(compile_genes(g).values()) for g in names.values()};children=[]
 for par in sorted(names,key=lambda a:(base[a]['net'],a))[:4]:
  for it in range(1,10001):
   partner=_lexicase(pop,sc,rng);g=_mutate(_cross(names[par],partner,rng,5),rng,tokens,5);sp=compile_genes(g);key=tuple(sp.values());keep=set(sp.values())&set(base[par]['spec'].values())&set(g)&set(names[par])
   if key not in seen and keep:
    seen.add(key);children.append(dict(id=f'M{len(children)}',parent=par,partner=next(k for k,v in names.items() if v==partner),genes=g,inherited=sorted(keep),attempt=it));break
  else:raise AssertionError('mutation replay exhausted')
 assert children==f['children'];ct['mutations_replayed']=len(children)
 # Actual data, not merely plan declarations: family partition.
 canon=lambda x:tuple(json.loads(x) if isinstance(x,str) else x)
 historic={canon(x['family']) for x in lines(RUN/'HISTORICAL.jsonl.gz')}
 fresh={canon(x['family']) for x in p['nn']};assert len(fresh)==24 and not historic&fresh
 rdev={x['family'] for x in read(RUN/'RAPFI_DEV.json')};rnew={x['family'] for x in p['rapfi']};assert len(rnew)==12 and not rdev&rnew
 ct['nn_train_families']=len(historic);ct['nn_fresh_families']=len(fresh);ct['rapfi_dev_families']=len(rdev);ct['rapfi_fresh_families']=len(rnew)
 # Check that C07 credit is genuinely the mean fresh whole-game contrast.
 fd=a['families']['NN'];spec={'OPTIONS':f['cv'][f['selected']]['spec'],**{k:v['spec'] for k,v in mods.items()}}
 e=s['evidence'][-1];assert e['id']=='C07_fresh_arena:'+a['lock']
 for t in mh.TOKENS:
  yes=[k for k,v in spec.items() if t in v.values()];no=[k for k in spec if k not in yes]
  if not yes or not no:assert t not in e['credits'];continue
  z=[statistics.mean(fd[k][j]['utility'] for k in yes)-statistics.mean(fd[k][j]['utility'] for k in no) for j in sorted(fd['OPTIONS'])]
  c=e['credits'][t];assert set(yes)==set(c['yes']) and set(no)==set(c['no']) and c['families']==len(z) and abs(c['mean']-statistics.mean(z))<1e-12
  ct['fresh_token_credits_verified']+=1
 dump(D/'REVIEW95.json',dict(counts=dict(ct),model=sha(D/'MODEL95.json'),arena=sha(D/'ARENA_LOCK.json'),stats=sha(D/'STATS95.json'),weights_before_C09=sha(D/'MATHHARNESS95.json'),scope='same-context review, actual callback replay and exact weight-lineage audit; no independent subagent or whole repo regression'))
 print('REVIEW_OK',dict(ct),flush=True)
if __name__=='__main__':main()
