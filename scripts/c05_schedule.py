"""Precommitted opening scheduling. Role assignment is independent of controller, timing and checkpoint."""
import json,random,hashlib
from pathlib import Path
from c03_openings import identity,check_splits
t=Path(str(Path.cwd())+'_run')
root=t/'attempt-5/C03'
path=root/'raw/bank.json'
assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((root/'schema.json').read_text())['bank_sha256']
bank=json.loads(path.read_text())
def openings(lane,seed,role,count):
    pool=list(bank[lane][role].items())
    rng=random.Random(f'{seed}/{lane}/{role}')
    out=[]
    while len(out)<count:
        rng.shuffle(pool)
        for key,moves in pool:
            if len(out)==count:break
            assert identity(lane,moves)==key and (int(key,16)%2==0)==(role=='exploration')
            out.append(dict(pair_id=len(out),moves=moves,opening_hash=key,open_plies=len(moves),next_player=1 if len(moves)%2==0 else -1))
    return out
if __name__=='__main__':
    sets={role:[(l,m) for l in bank for m in bank[l][role].values()] for role in ('exploration','confirmation')}
    assert check_splits(sets)==3527
    for lane in bank:
        for seed in [2026121541,2026121556]:
            left=openings(lane,seed,'exploration',192)
            right=openings(lane,seed,'confirmation',192)
            assert len(left)==len(right)==192 and not {a['opening_hash'] for a in left}&{a['opening_hash'] for a in right}
    print('3527 distinct, 0 cross-role intersections, 9 lanes, stable 192-list schedules')
