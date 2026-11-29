from paths82 import D,ROOT,T,read,sha,family
from data82 import raw
from audit80 import winner
import collections as C,json,random
def main():
 p=read(D/'HISTORY_PLAN82.json');l=read(D/'HISTORY_LOCK82.json')
 assert l['plan']==sha(D/'HISTORY_PLAN82.json') and l['source']==sha(D/'history_arena82.py')
 assert p['binary']==sha(T/'mcts_history82') and p['source']==sha(ROOT/'src/mcts_server/k47_nn.rs') and p['bridge']==sha(D/'history_bridge82.py') and p['parent_plan']==sha(D/'PLAN82.json')
 assert sha(D/'HISTORY_LOCK82.json')==sha(T/'HISTORY_LOCK82.json')
 for v in p['models'].values():assert sha(v['path'])==v['sha256']
 assert len({tuple(family(j['opening'])) for j in p['jobs']})==len(p['jobs'])
 ct=C.Counter();seen=set();arms={a:C.Counter() for a in ('C0','U8')};paired=C.defaultdict(list);depths=C.Counter()
 for f in l['files']:
  assert sha(D/f['file'])==f['sha256'];part=C.Counter();fd={int(k):v for k,v in f['depths'].items()};depths.update(fd)
  for ep in raw(D/f['file']):
   assert set(ep)==set(arms);g=ep['C0'];j=g['job'];s=g['seed'];color=g['color'];k=j['id'],s,color
   assert j in p['jobs'] and s in p['seeds'] and color in (-1,1) and k not in seen;seen.add(k)
   for a,g in ep.items():
    assert g['policy']==a and g['job']==j and g['seed']==s and g['color']==color
    h=j['opening'].copy();nn=0;q=arms[a]
    for r in g['rows']:
     side=1-2*(len(h)%2);role='Q' if side==color else 'B'
     assert winner(h) is None and r['player']==side and r['role']==role
     m=r['move'];assert type(m) is int and 0<=m<49 and m not in h
     assert r['nn']>=0 and r['hits']>=0 and r['logical']==r['nn']+r['hits']
     if role=='B':assert r['cap']==32 and r['decision'] is None
     elif r['decision'] is not None:assert r['cap']==(4 if a=='C0' else 8)
     h.append(m);nn+=r['nn'];part['moves']+=1;part['logical']+=r['logical'];part['hits']+=r['hits'];q[role+'moves']+=1;q[role+'nn']+=r['nn'];q[role+'wall_ns']+=r['wall_ns']
    w=winner(h);assert w is not None and h==g['history'] and w==g['winner'] and g['score2']==1+color*w and nn==g['nn']
    part['games']+=1;part['physical']+=nn;q['games']+=1;q['wins']+=int(w==color);q['draws']+=int(w==0);q['score2']+=g['score2']
   paired[j['id']].append((ep['C0']['score2']-ep['U8']['score2'])/2)
   part['episodes']+=1
  part['feature_rows']=sum(fd.values());part['leaf_rows']=sum(v for k,v in fd.items() if k>0)
  assert part['feature_rows']==part['physical'] and dict(part)==f['counts'];ct.update(part)
 assert dict(ct)==l['counts'] and seen=={(j['id'],s,c) for j in p['jobs'] for s in p['seeds'] for c in (-1,1)}
 fs=[sum(v)/len(v) for v in paired.values()];rng=random.Random(202611298209);bs=sorted(sum(rng.choice(fs) for _ in fs)/len(fs) for _ in range(4000))
 metrics={a:dict(score=q['score2']/(2*q['games']),wins=q['wins'],draws=q['draws'],games=q['games'],nn_move=q['Qnn']/q['Qmoves'],nn_game=q['Qnn']/q['games'],wall_ms_game=q['Qwall_ns']/q['games']/1e6) for a,q in arms.items()}
 out=dict(counts=dict(ct),depths=dict(depths),arms={a:dict(q) for a,q in arms.items()},metrics=metrics,paired=dict(delta=sum(fs)/len(fs),ci95=[bs[100],bs[3899]]),scope='independent replay of recorded games, counters and hashes; feature equality checked at every callback during run, raw features not persisted')
 (D/'HISTORY_SUMMARY82.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('HISTORY_AUDIT_PASS',json.dumps(out),flush=True)
if __name__=='__main__':main()
