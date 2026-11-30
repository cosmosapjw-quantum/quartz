from paths99 import *
from arena99 import check
from data95 import lines
import fit99,weights99 as ww,weights95 as mh,policy98 as pol,live95 as old
import collections as C,subprocess,statistics
def main():
 p,m,rp,hm,mods96,mods,learn,fz=check();a=read(D/'AUDIT99.json');b=read(D/'MULTIAUDIT99.json');s=read(D/'STATS99.json')
 assert a['lock']==sha(D/'ARENA_LOCK99.json') and b['lock']==sha(D/'MULTILOCK99.json') and s['arena']==sha(D/'AUDIT99.json') and s['multi']==sha(D/'MULTIAUDIT99.json')
 l=read(D/'ARENA_LOCK99.json');ct=C.Counter();ctx=old.nn_setup()
 for f in l['files']:
  path=D/'evidence'/f['file'];assert sha(path)==f['sha256']
  if f['lane']!='NN':continue
  idx={}
  for g in lines(path):
   idx[(g['job']['id'],g['arm'],g['color'])]=g
   for r in g['rows']:
    if r['arm'] not in mods:continue
    z=r['receipt'];t=z['trace99'];snap=z.get('prefix87',{}).get('trace',[])
    assert len(t)==len(snap)
    c=pol.Controller(mods[r['arm']],g['seed'],ctx,old.base_decision)
    for x,y in zip(snap,t):assert c(x)==(y['go'],y['move'])
    assert c.trace==t;ct.update(nn_root_receipts=1,nn_callback_stages=len(t))
  for k,g in idx.items():
   if g['arm'] not in mods:continue
   q=idx[(k[0],'COMPACT_GEOM',k[2])]
   assert g['history']==q['history'] and g['winner']==q['winner']
   for x,y in zip(g['rows'],q['rows']):assert all(x[k]==y[k] for k in ('move','calls','visits','route'))
   ct['nn_geom_paths']+=1
 state=read(ww.P);par=read(P98/'MATHHARNESS98.json');assert state['origin99_parent']==sha(P98/'MATHHARNESS98.json')
 fit=read(D/'MUTATION99.json');bk=Path.home()/'Dropbox/personal_projects/quartz_origin99_resident_backups';ledger=[json.loads(x) for x in (bk/'STAGES.jsonl').read_text().splitlines()]
 c2=next(x for x in ledger if x['stage']=='C02');raw=subprocess.check_output(['git','show',c2['commit']+':'+str(ww.P.relative_to(ROOT))],cwd=ROOT)
 assert hashlib.sha256(raw).hexdigest()==fit['weights']==c2['weights'];before=json.loads(raw);spec,children=fit99.make_specs(before)
 assert children==fit['children'] and before['bank']==fit['bank']
 # Exact NN family contrast and weight-lineage replay.
 es=state['evidence'][len(par['evidence']):];assert len(es)==1
 e=es[0];f=a['families']['NN']
 for t,v in e['credits'].items():
  q=[statistics.mean(f[k][j]['utility'] for k in v['yes'])-statistics.mean(f[k][j]['utility'] for k in v['no']) for j in sorted(f['N0'])]
  assert abs(statistics.mean(q)-v['mean'])<1e-12
 trial=dict(masses=par['masses'].copy(),evidence=[]);mh.update(trial,e['id'],e['credits']);assert trial['masses']==state['masses'] and mh.bank(trial)==state['bank']
 assert len(state['origin99_updates'])==3
 for name in ('DEV99_LOCK.json','ARENA_LOCK99.json','MULTILOCK99.json'):
  q=read(D/name)
  for ff in q['files']:assert sha(D/'evidence'/ff['file'])==ff['sha256'];ct['raw_shards']+=1
 q=read(D/'MULTILOCK99.json')['partial'];assert sha(D/'evidence'/q['file'])==q['sha256'];ct['raw_shards']+=1
 assert sha(D/'evidence'/'TIMING99.jsonl.gz')==read(D/'TIMING99.json')['raw'];ct['raw_shards']+=1
 for f,h in read(D/'BINARY99.json')['source'].items():assert sha(ROOT/f)==h
 for f,h in read(D/'BINARY99.json')['binaries'].items():assert sha(f)==h
 ct['rapfi_guard_games']=a['guard_differential']['games'];ct['rapfi_saved']=a['guard_differential']['saved']
 for k,v in b['lanes'].items():ct['multi_guard_games']+=v['guard']['games'];ct['multi_saved']+=v['guard']['saved']
 # Disjoint named family identities. Hex evaluator twins deliberately share positions.
 assert not {j['family'] for j in p['rapfi'] if j['split']=='DEV'}&{j['family'] for j in p['rapfi'] if j['split']=='ARENA'}
 oldnn={tuple(j['family']) for j in read(P98/'PLAN98.json')['nn']};assert not oldnn&{tuple(j['family']) for j in p['nn']}
 dump(D/'REVIEW99.json',dict(counts=dict(ct),mutations=len(children),nn_credit_tokens=len(e['credits']),source=sha(Path(__file__)),scope='same-context review, actual trace replay, lineage/hash verification and paired game receipts; no independent native subagent'))
 print('REVIEW99_OK',dict(ct),'mutations',len(children),'credit_tokens',len(e['credits']),flush=True)
if __name__=='__main__':main()
