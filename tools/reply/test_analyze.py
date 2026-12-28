"""Synthetic controls only. Run python tools/reply/test_analyze.py."""
import copy
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as a
import rules


def fixture(game, clock, seed, i, x, y):
    n = a.GAMES[game]
    board = rules._start(n)
    side = 1
    if n == 15:
        opening = [0, 30, 1, 32, 2, 34, 4, 36]
        moves = [(5, 217), (38, 216), (3, 215)]
        result = 1
    else:
        path = []
        while (acts := rules._othello(board, side)):
            h = min(acts)
            if h != 64:
                board[h] = side
                for j in acts[h]:
                    board[j] = side
            path.append((h, len(acts)))
            side *= -1
        opening = [h for h, _ in path[:8]]
        moves = path[8:]
        result = (sum(board) > 0)-(sum(board) < 0)
    trace = []
    for j, (h, k) in enumerate(moves):
        late = i == 0 and j < 2
        side = 1-2*(j % 2)
        mode = x if side == 1 else y
        eligible = int(n == 15)
        added = eligible * (mode != "Direct")
        trace.append(dict(sims=2, sumsq=4, active=1, kept=min(k, 4), frontier=2, plies=3,
                          deep=0, maxpath=2, prep=90, cpu=1000, wall=clock*1000+late,
                          signature=seed+i, legal=k, player=side, late=late, action=h,
                          changed=False, restored_played=False, ties=1,
                          skipped_below=eligible-added, swaps_below=0,
                          eligible=eligible, screens=eligible*(mode in ("Risk", "Sham")),
                          added=added, followed=added, extra_visits=added))
    return dict(n=n, width=4, fixed=0, time=clock*1000, seed=1101000+1000*(seed-291201),
                opening=opening, trace=trace, index=i, plus=x, minus=y, result=result,
                scored=-1 if not i else result, load_cpu=7000, load_wall=7100)


def store(folder, name, rows):
    with gzip.open(folder / (name+".jsonl.gz"), "wt") as st:
        for row in rows:
            print(json.dumps(row), file=st)


class Cases(unittest.TestCase):
    def test_tails(self):
        perfect = a.statistics([24]*8, True)
        self.assertEqual(perfect["sign_p"], 2/256)
        self.assertEqual(perfect["ci"], [1., 1.])
        self.assertEqual(a.statistics([12]*8, True)["sign_p"], 1.)
        self.assertEqual(a.statistics([0, 24]*4, True)["sign_p"], 1.)
        self.assertGreater(a.statistics([9, 15]*4, True)["ci"][1],
                           a.statistics([9, 15]*4, False)["ci"][1])

    def test_first_late_and_calibration(self):
        blocks = [[fixture("g15", 3500, seed, i, x, y)
                   for i in range(6) for x, y in sorted(a.SCHEDULE)] for seed in a.SEEDS]
        train = dict(cpu=1., wall=1.)
        fit = dict(cpu=.12, wall=.12)
        for opponent in a.OPPONENTS:
            stat = a.compare(blocks, opponent, train, fit, True)
            self.assertEqual(stat["matched"], opponent == "Sham")
            self.assertEqual(stat["first_loss"], [8, 8])
            self.assertEqual(stat["late_games"], 16)
            self.assertEqual(stat["strict_wdl"], [48, 0, 48])
            self.assertEqual(stat["prefix_moves"], [128, 128])
            self.assertEqual(stat["cost"]["cpu"]["service"], [144e-6, 144e-6])
            self.assertEqual(stat["cost"]["cpu"]["prefix"], [128e-6, 128e-6])
            self.assertAlmostEqual(stat["cost"]["cpu"]["full"][0], 1+.12+56e-6+144e-6)
            self.assertAlmostEqual(stat["cost"]["cpu"]["full"][1],
                                   1+(opponent == "Sham")*.12+56e-6+144e-6)

    def test_invalid_gate(self):
        t = fixture("g15", 3500, 291201, 1, "Risk", "Direct")["trace"][0]
        a.validate_tick(t, "Risk")
        for key, value in [("added", 2), ("eligible", 0), ("screens", 0), ("followed", 0),
                           ("extra_visits", 3), ("kept", 5), ("sumsq", 1)]:
            with self.assertRaises(AssertionError):
                a.validate_tick(dict(t, **{key: value}), "Risk")
        with self.assertRaises(AssertionError):
            a.validate_tick(t, "Direct")

    def test_complete_design(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)
            fits = []
            for g in a.GAMES:
                for s in a.SEEDS:
                    tag = f"{g}-{s}"
                    fits.append(dict(game=g, seed=s, model=tag, data=tag, steps=600,
                                     games=1024, parity=0, cpu=1., clock=1., rows=10))
                    gate = dict(seed=3101000+1000*(s-291201), examples=[None]*64,
                                gate={}, cpu=2000000, wall=3000000)
                    (dst/(tag+"-fit.json")).write_text(json.dumps(gate))
                    (dst/(tag+"-gate.json")).write_text("{}")
                    for t in a.CLOCKS:
                        rows = [fixture(g, t, s, i, x, y)
                                for i in range(6) for x, y in sorted(a.SCHEDULE)]
                        store(dst, f"{tag}-{t}", rows)
            store(dst, "fits", fits)
            digest = hashlib.sha256((dst/"fits.jsonl.gz").read_bytes()).hexdigest()
            (dst/"env.json").write_text(json.dumps(dict(cpu=[5], fits=digest)))
            out = a.study(dst, dst)
            self.assertEqual(out["games"], 1152)
            self.assertEqual(out["cells"]["g15_7000"]["opening"]["Risk"]["moves"], 144)
            self.assertEqual(out["cells"]["g15_7000"]["opening"]["Fifth"]["moves"], 48)
            self.assertEqual(out["late_games"], 192)
            self.assertEqual(out["late_moves"], 384)
            self.assertFalse(out["joint_positive"])
            self.assertEqual(out["total_calibration"], dict(cpu=.032, wall=.048))
            path = "g15-291201-7000"
            prev = a.load(dst, path)
            alt = copy.deepcopy(prev)
            alt[0]["trace"][0]["signature"] += 1
            store(dst, path, alt)
            with self.assertRaises(AssertionError):
                a.study(dst, dst)
            store(dst, path, [prev[1]] + prev[1:])
            with self.assertRaises(AssertionError):
                a.study(dst, dst)


if __name__ == "__main__":
    unittest.main()
