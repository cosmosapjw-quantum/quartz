from paths89 import D,T,P88,ROOT,read,sha
from data83 import raw
from audit_rapfi88 import row,a
from rapfi89 import setup
import collections as C,random,json,subprocess,numpy as np
def main():
 p=setup();l=read(D/'RAPFI_ARENA_LOCK.json')
 assert l['model']==sha(P88/'RAPFI_MODEL88.json')==p['model'] and l['source']==sha(D/'rapfi89.py') and l['plan']==sha(D/'RAPFI_PLAN89.json')
 assert p['table']==read(P88/'RAPFI_MODEL88.json')['table']
 for q in p['prior_locks']:assert sha(ROOT/q['path'])==q['sha256']
 assert len({j['family'] for j in p['jobs']})==64
 cmt='7939f1a4dbc9e0bc58a0712c089e3b321c012bb9'
 assert subprocess.check_output(['git','show',cmt+':'+str((D/'RAPFI_PLAN89.json').relative_to(ROOT))])==(D/'RAPFI_PLAN89.json').read_bytes()
 assert not any('/RAPFI_ARENA_' in x for x in subprocess.check_output(['git','ls-tree','-r','--name-only',cmt,str(D.relative_to(ROOT))],text=True).splitlines())
 fam=C.defaultdict(lambda:C.defaultdict(C.Counter));total=C.Counter();same=C.Counter();discord=C.Counter();seen=set()
 for f in l['files']:
  assert sha(D/f['file'])==f['sha256'];ct=C.Counter()
  for ep in raw(D/f['file']):
   assert set(ep)==set(p['arms']);g0=ep['Q96'];j,color=g0['job'],g0['color'];key=(j['id'],color);assert j in p['jobs'] and key not in seen;seen.add(key)
   for k,g in ep.items():
    assert g['mode']==g['policy']==k and g['job']==j and g['color']==color
    h=j['opening'].copy();c=C.Counter();cap=p['table'] if k=='ADAPT' else p['hedge'] if k=='HEDGE' else int(k[1:])
    for r in g['rows']:
     q=1-2*(len(h)%2)==color;c.update(row(r,h,color,cap))
     if q and r['nn']>0:c['cap'+str(r['selected_cap'])]+=1
     h.append(r['move'])
    aa,bb,w=a.v.replay(h,15);assert w==g['winner'] and (w or aa|bb==a.v.G[15][1]) and h==g['history'] and g['score2']==1+color*w and g['nn']==c['Qnn']+c['Bnn']
    c['games']=1;c['score2']=g['score2'];fam[j['id']][k].update(c);ct['games']+=1;ct['moves']+=c['moves'];ct['nn']+=g['nn']
    same[k]+=all(g[f]==g0[f] for f in ('history','score2','nn'));discord[k]+=g['score2']!=g0['score2']
   ct['episodes']+=1
  assert dict(ct)==f['counts'];total.update(ct)
 assert dict(total)==l['counts'] and len(seen)==128
 def stat(c):return dict(games=c['games'],score=c['score2']/2/c['games'],nn_game=c['Qnn']/c['games'],nn_move=c['Qnn']/c['Qmoves'],own_nn=c['Qnn'],own_moves=c['Qmoves'],cpu_ms_game=c['Qcpu_ns']/c['games']/1e6,cap_hist={k:c['cap'+str(k)] for k in (64,80,96)})
 def agg(ids):
  out=C.defaultdict(C.Counter)
  for i in ids:
   for k,c in fam[i].items():out[k].update(c)
  return {k:stat(c) for k,c in out.items()}
 ids=list(fam);s=agg(ids);rng=random.Random(89);ds={k:[] for k in s if k!='Q96'}
 for i in range(4000):
  u=agg(rng.choices(ids,k=len(ids)))
  for k in ds:ds[k].append([u[k]['score']-u['Q96']['score'],1-u[k]['nn_game']/u['Q96']['nn_game'],1-u[k]['nn_move']/u['Q96']['nn_move']])
 out=dict(arena=dict(total),stats=s,same_q96=dict(same),discord=dict(discord),ci={k:np.quantile(v,[.025,.975],axis=0).tolist() for k,v in ds.items()},proof=dict(a.CT),frozen_model=p['model'])
 (D/'RAPFI_AUDIT89.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('RAPFI AUDIT',json.dumps(out),flush=True)
if __name__=='__main__':main()
