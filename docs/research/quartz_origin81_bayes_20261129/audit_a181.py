"""Independent original-path diagnostic audit; mixed-encoder lane excluded."""
from plan81 import D,T,read,sha,P77
import sys,collections as C,gzip,json,random
sys.path.insert(0,str(P77));from audit77 import winner
p=read(D/'A1_PLAN81.json');l=read(D/'A1_ORIGINAL_LOCK81.json')
assert l['plan']==sha(D/'A1_PLAN81.json') and l['source']==sha(D/'a1_original81.py')
assert sha(T/'mcts_demo')==p['binary']
for v in p['models'].values():assert sha(v['path'])==v['sha256']
seen=set();total=C.Counter();m=C.Counter();seeds={};byfam=C.defaultdict(list)
for f in l['files']:
 assert sha(D/f['file'])==f['sha256'];part=C.Counter()
 with gzip.open(D/f['file'],'rt') as ff:
  for ep in map(json.loads,ff):
   assert set(ep)=={'A1'};g=ep['A1'];j=g['job'];seed=g['seed'];color=g['color'];key=(j['id'],seed,color)
   assert j in p['jobs'] and seed in p['seeds'] and color in (-1,1) and key not in seen;seen.add(key)
   h=j['opening'].copy();nn=0
   for r in g['rows']:
    assert winner(h) is None;side=1-2*(len(h)%2);role='Q' if side==color else 'B'
    assert r['role']==role and r['engine']==('A1' if role=='Q' else 'AZ') and r['player']==side
    assert r['move'] not in h and 0<=r['move']<49
    assert type(r['nn']) is int and r['nn']>=0 and r['nn']==r['budget']['evaluator_calls']
    assert r['manifest']['benchmark_safe'] and r['manifest']['requested_iteration_limit']==96
    assert r['root_encoding_verified']==bool(r['nn']) and r['root_encoding']=='rust_board_only_repeated_history'
    nn+=r['nn'];h.append(r['move']);m[role+'nn']+=r['nn'];m[role+'moves']+=1;m[role+'wall_ns']+=r['wall_ns'];m[role+'overshoot']+=int(r['budget']['evaluator_calls']>97)
   w=winner(h);assert w is not None and w==g['winner'] and h==g['history'] and g['score2']==1+color*w and g['nn']==nn
   part.update(games=1,moves=len(g['rows']),physical=nn,episodes=1)
   m.update(games=1,wins=int(g['score2']==2),draws=int(g['score2']==1),score2=g['score2'])
   seeds.setdefault(str(seed),[]).append(g['score2']/2);byfam[j['id']].append(g['score2']/2)
 assert dict(part)==f['counts'];total.update(part)
assert dict(total)==l['counts'] and seen=={(j['id'],s,c) for j in p['jobs'] for s in p['seeds'] for c in (-1,1)}
rng=random.Random(202611298109);x=[sum(byfam[i])/len(byfam[i]) for i in sorted(byfam)]
bs=sorted(sum(rng.choices(x,k=len(x)))/len(x) for _ in range(4000))
out=dict(counts=dict(total),score=m['score2']/(2*m['games']),wins=m['wins'],draws=m['draws'],seed_scores={s:sum(v)/len(v) for s,v in seeds.items()},family_bootstrap_ci95=[bs[99],bs[3899]],a1_nn_move=m['Qnn']/m['Qmoves'],az_nn_move=m['Bnn']/m['Bmoves'],a1_nn_game=m['Qnn']/m['games'],az_nn_game=m['Bnn']/m['games'],a1_wall_ms_game=m['Qwall_ns']/m['games']/1e6,az_wall_ms_game=m['Bwall_ns']/m['games']/1e6,raw=dict(m),scope='source-reconstructed A1 versus original AZ96, same weights and repeated-history encoding, cache disabled; historical report missing; not candidate-versus-A1 P2')
(D/'A1_ORIGINAL_SUMMARY81.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(out,indent=2,sort_keys=True))
