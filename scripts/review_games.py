"""Reconstruct outcomes from wire replies and compare them to labels, without the arena or training modules."""
import collections,json,sys,gzip,math,hashlib,statistics
import numpy as np
from pathlib import Path
t=Path(str(Path.cwd())+'_run')
g,h=map(Path,sys.argv[1:3])
def read(p):return json.loads(p.read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
def lines(p):
    with gzip.open(p) as f:yield from map(json.loads,f)
def valid(d):
    assert (d/'done').exists()
    p,=[r.parent for r in d.glob('trial.*/exit') if r.read_text().strip()=='0']
    return p
def moves(p):
    for r in lines(p):
        assert 'failure' not in r and r.get('rtt_ns',1)>0 and not {'timeout','error','error_code'}&r['response'].keys()
        if r['request']['cmd']=='move':yield r
direct=read(g/'direct192.json')
groups='tictactoe othello6,othello8 gravity_connect4 hex5 chess gomoku7,gomoku15_omok go9_cn'.split()
lanes=' '.join(groups).replace(',',' ').split()
macro=lambda m:np.mean([np.mean([m[l] for l in group.split(',')],axis=0) for group in groups],axis=0)
scores={}
boot={}
rng=np.random.default_rng(2026121628)
total=0
for lane in lanes:
    p=valid(g/'raw/direct192'/lane)
    m=read(p/'manifest.json')
    score=collections.defaultdict(list)
    counts=collections.Counter()
    raw=iter(moves(p/'moves.jsonl.gz'))
    for j,op in enumerate(m['openings']):
        key=sha(json.dumps([lane,op['moves']],separators=(',',':')).encode())
        assert key==op['opening_hash']
        for a in (1,-1):
            history=op['moves'].copy()
            player=op['next_player']
            while True:
                r=next(raw)
                q,b=r['request'],r['response']
                assert q['moves']==history and r['pair']==j and (r['side']=='S')==(player==a)
                assert b['evaluator_sha256']==m['model'] and b['observer_sha256']==m['observer'] and b['budget_scope']=='search'
                total+=1
                if b['next_is_terminal']:
                    z=b['next_outcome_p1']*a
                    score[key].append((1+z)/2)
                    counts[{-1:'loss',0:'draw',1:'win'}[z]]+=1
                    break
                player=b['next_player']
                history.append(b['move_str'] if lane=='chess' else b['chosen_idx'])
    assert next(raw,None) is None and counts==direct['lanes'][lane]['status'] and sum(counts.values())==384
    pts=np.array([sum(s) for s in score.values()])
    n=np.array([len(s) for s in score.values()])
    draw=rng.integers(len(n),size=(10000,len(n)))
    boot[lane]=pts[draw].sum(1)/n[draw].sum(1)
    scores[lane]=pts.sum()/n.sum()
lo=statistics.quantiles(macro(boot),n=20,method='inclusive')[0]
assert abs(lo-direct['lower95'])<1e-12 and lo>=.48
result=dict(direct_moves=total,score=macro(scores),lower95=lo)
arena=read(g/'arena.json')
for k in range(1,7):
    p=valid(g/f'raw/suites/control{k}')
    s=arena['suites'][str(k)]
    outcomes=collections.Counter()
    stream=iter(moves(p/'calls.jsonl.gz'))
    for pair in read(next(p.glob('suite*.json')))['pairs']:
        for game in pair['games']:
            z='cap'
            for ply in range(pair['open_plies'],len(game['moves'])):
                r=next(stream)
                q,b=r['request'],r['response']
                assert b['evaluator_sha256']==s['evaluator'] and q['moves']==game['moves'][:ply]
                assert (r['side']%2==0)==(b['controller_mode']=='quartz_prod')
                assert game['moves'][ply]==(b['move_str'] if pair['lane']=='chess' else b['chosen_idx'])
                if b['next_is_terminal']:
                    assert ply+1==len(game['moves'])
                    z={-1:'loss',0:'draw',1:'win'}[b['next_outcome_p1']*game['a_player']]
            outcomes[z]+=1
    assert next(stream,None) is None
    for label,key in zip(['win','draw','loss','cap'],['W','D','L','C_cap']):assert outcomes[label]==s['stats']['total_'+key]
    result['suite'+str(k)]=outcomes
training=read(h/'training.json')
states=0
games=0
seen={}
for i in range(7):
    p=valid(h/f'raw/self{i}')
    wire=iter(moves(p/'calls.jsonl.gz'))
    recs=iter(lines(p/'data.jsonl.gz'))
    conf=read(p/'games.json')
    for game in conf['games']:
        games+=1
        assert game['finished']
        for j in range(game['count']):
            state=next(recs)
            r=next(wire)
            q,b=r['request'],r['response']
            assert state['_source_tag']==r['tag']==game['tag'] and state['game_id']==r['game']==game['gid']
            assert state['finished'] and b['evaluator_sha256']==conf['guide']
            assert state['visit_probs']==b['visit_probs'] and q['moves']==game['moves'][:state['ply']]
            assert state['terminal_z']==state['player']*game['outcome']
            assert state['opening']==game['opening']
            assert b['next_is_terminal']==(j==game['count']-1)
            if b['next_is_terminal']:assert b['next_outcome_p1']==game['outcome']
            role=i in (0,6)
            assert seen.setdefault(state['opening'],role)==role
            states+=1
    assert next(wire,None) is next(recs,None) is None
assert states==training['states'] and games==training['finished']
result.update(training_moves=states,training_games=games)
print(json.dumps(result))
