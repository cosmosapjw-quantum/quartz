"""Replay complete native traces using scalar rules alone. No engine imports."""
from itertools import product


def _must(condition, msg):
    if not condition:
        raise AssertionError(msg)


def _ray(n, x, dr, dc):
    r, c = divmod(x, n)
    while True:
        r, c = r + dr, c + dc
        if not (0 <= r < n and 0 <= c < n):
            return
        yield r*n+c


_DIRECTIONS = tuple((r, c) for r, c in product((-1, 0, 1), repeat=2) if r or c)
_RAYS = tuple(tuple(tuple(_ray(8, a, dr, dc)) for dr, dc in _DIRECTIONS)
              for a in range(64))


def _flips(b, x, side):
    flipped = []
    for ray in _RAYS[x]:
        for j, a in enumerate(ray):
            if b[a] != -side:
                if j and b[a] == side:
                    flipped.extend(ray[:j])
                break
    return flipped


def _othello(b, side):
    moves = {}
    for x, v in enumerate(b):
        if not v:
            flips = _flips(b, x, side)
            if flips:
                moves[x] = flips
    if moves:
        return moves
    if any(not v and _flips(b, x, -side) for x, v in enumerate(b)):
        return {64: []}
    return {}


def _five(b, x):
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        length = 1
        for sign in (1, -1):
            for a in _ray(15, x, sign*dr, sign*dc):
                if b[a] != b[x]:
                    break
                length += 1
        if length >= 5:
            return True
    return False


def _start(n):
    _must(type(n) is int and n in (8, 15), 'unknown board')
    b = [0]*(n*n)
    if n == 8:
        b[27] = b[36] = -1
        b[28] = b[35] = 1
    return b


def check(row):
    """Return the number of mandatory passes, including any opening passes."""
    n = row['n']
    b = _start(n)
    side = 1
    result = None
    passes = late = 0
    opening = row['opening']
    _must(len(opening) == 8 and row['trace'], 'incomplete opening or empty trace')
    states = [(x, None) for x in opening] + [(t['action'], t) for t in row['trace']]
    for ply, (x, tick) in enumerate(states):
        _must(result is None, ('move after terminal', ply))
        _must(type(x) is int, ('noninteger action', ply))
        if n == 8:
            moves = _othello(b, side)
            _must(x in moves, ('illegal placement or pass', ply, side, x, list(moves)))
            count = len(moves)
        else:
            _must(0 <= x < 225 and b[x] == 0, ('illegal placement', ply, side, x))
            count = b.count(0)
        if tick is not None:
            _must(type(tick['player']) is int and tick['player'] == side, ('player', ply))
            _must(type(tick['legal']) is int and tick['legal'] == count,
                  ('legal count', ply, count, tick['legal']))
            if 'late' in tick:
                claimed = tick['late']
                _must(type(claimed) is bool, ('late flag', ply))
                if 'time' in row and 'fixed' in row:
                    actual = row['fixed'] == 0 and (tick['wall'] > row['time'] or tick['sims'] == 0)
                    _must(claimed == actual, ('incorrect late flag', ply))
                if claimed and not late:
                    late = side
        if n == 8:
            if x == 64:
                passes += 1
            else:
                b[x] = side
                for j in moves[x]:
                    b[j] = side
        else:
            b[x] = side
            if _five(b, x):
                result = side
            elif count == 1:
                result = 0
        side = -side
    if n == 8:
        _must(not _othello(b, side), 'truncated Othello game')
        diff = sum(b)
        result = (diff > 0) - (diff < 0)
    _must(result is not None, 'truncated Gomoku game')
    _must(type(row['result']) is int and row['result'] == result,
          ('terminal result', result, row['result']))
    if 'scored' in row:
        score = -late if late else result
        _must(type(row['scored']) is int and row['scored'] == score, ('scored', score))
    return passes


if __name__ == '__main__':
    from copy import deepcopy
    import gzip
    import json
    from pathlib import Path
    import sys

    def rejects(item):
        try:
            check(item)
        except AssertionError:
            return
        raise AssertionError('invalid trace accepted')

    # A six-stone overline split into two parts until the last move.
    g = dict(n=15, opening=[0, 30, 1, 32, 2, 34, 4, 36],
             trace=[dict(action=x, player=(-1)**i, legal=217-i)
                    for i, x in enumerate([5, 38, 3])], result=1)
    _must(check(g) == 0, 'unexpected pass')
    rejects(dict(g, result=-1))
    rejects(dict(g, trace=g['trace'][:-1]))
    rejects(dict(g, trace=g['trace']*2))
    for key, bad in [('legal', 216), ('player', -1), ('action', 0)]:
        wrong = deepcopy(g)
        wrong['trace'][0][key] = bad
        rejects(wrong)
    initial = _start(8)
    _must(set(_othello(initial, 1)) == {19, 26, 37, 44}, 'black opening')
    _must(set(_othello(initial, -1)) == {20, 29, 34, 43}, 'white opening')
    x = [1, -1, 0] + [1]*61
    _must(_othello(x, -1) == {64: []} and _othello(x, 1) == {2: [1]}, 'forced pass')
    _must(not _othello([1]*63+[0], 1), 'terminal with vacancy')
    games = plies = total_passes = 0
    for name in sys.argv[1:]:
        op = gzip.open if Path(name).suffix == '.gz' else open
        with op(name, 'rt') as f:
            for i, line in enumerate(f):
                row = json.loads(line)
                try:
                    total_passes += check(row)
                except Exception as ex:
                    raise AssertionError((name, i+1, str(ex))) from ex
                games += 1
                plies += len(row['trace'])
    print(json.dumps(dict(games=games, traced_plies=plies, passes=total_passes)))
