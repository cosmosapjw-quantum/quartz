import pytest
from tools.v13 import a5_deadline as d


@pytest.mark.parametrize("game", d.GAMES)
def test_panel(game):
    cases = d.panel(game)
    assert len(cases) == 20
    assert len({tuple(x[0]) for x in cases}) == 20
    assert sum(table is not None for _, table in cases) == (10 if game == "hex5" else 0)
    for moves, table in cases:
        assert d.rt.history(game, moves) == moves
        if table:
            legal = [i for i, _, _ in table]
            assert min(d.regret(a, table, legal) for a in legal) == 0


@pytest.mark.parametrize(
    "table",
    [
        [[0, 1, 1]],
        [[0, 1, 1], [0, 1, 1]],
        [[0, 1, 1], [1, -1, 1]],
        [[0, False, 0], [1, -1, -1]],
    ],
)
def test_partial_or_duplicate_bounds_rejected(table):
    with pytest.raises(ValueError):
        d.regret(0, table, [0, 1])


def test_unknown_is_not_zero_regret():
    assert d.regret(0, None, [0, 1]) is None
    assert d.regret(0, [[0, -1, -1], [1, 1, 1]], [0, 1]) == 2


def test_unique_ledger_by_epoch():
    a = dict(conn_epoch=1, call_seq=18, phase="worker_batch_item", n_rows=3)
    b = dict(a, conn_epoch=2)
    c = dict(conn_epoch=2, call_seq=19, phase="worker_expired_skip")
    assert d.audit_frames([a, b, c], [3, 3]) == 6
    for rows, sizes in [
        ([a, a], [3, 3]),
        ([a, b], [6]),
        ([c], [0]),
        ([dict(a, n_rows=-1)], [-1]),
        ([dict(c, phase="unseen")], []),
    ]:
        with pytest.raises(ValueError):
            d.audit_frames(rows, sizes)


@pytest.mark.parametrize(
    "reason",
    [
        "transport",
        "illegal",
        "evaluator",
        "engine",
        "encoding",
        "correlation",
        "unexpected_output",
        "end",
    ],
)
def test_discard(reason):
    assert not d.recycle("reuse", reason, False, True)


@pytest.mark.parametrize("reason", ["timeout", "late"])
def test_reuse_only_after_quiescence(reason):
    assert d.recycle("reuse", reason, False, True)
    assert not d.recycle("reload", reason, False, True)
    for alive, retired in [(True, True), (False, False), (True, False)]:
        with pytest.raises(ValueError):
            d.recycle("reuse", reason, alive, retired)


def trial():
    rows = []
    sessions = []
    for j in range(20):
        if j == 0 or rows[-1]["restart"]:
            sessions.append(
                dict(
                    pid=j,
                    cached=bool(j),
                    warm_frames=1,
                    trace=[
                        dict(
                            conn_epoch=1,
                            call_seq=1,
                            n_rows=3,
                            phase="worker_batch_item",
                        )
                    ],
                    physical=3,
                    witness="check",
                    reason="end",
                    closed_ns=401,
                )
            )
        g = sessions[-1]
        delay = j in d.LATE
        if delay:
            g["reason"] = "timeout"
        stamp = (j + 1) * 9000000
        rows.append(
            dict(
                pid=g["pid"],
                generation=len(sessions),
                seed=8500000 + j,
                delay=delay,
                reason="timeout" if delay else None,
                response=not delay,
                restart=delay,
                start=stamp - 5000000,
                returned=stamp,
                ns=5000000,
                gap=9000000,
                probe_ns=100000,
                regret=None,
                submitted=True,
            )
        )
    return dict(
        sessions=sessions,
        arm="reuse",
        weights=d.PIN,
        rep=0,
        rows=rows,
        elapsed_ns=180000000,
    )


def test_include_recovery():
    result = d.summary([trial()])
    assert result["physical"] == 0
    assert result["physical_with_warm"] == 9
    assert result["after"]["median_ms"] == 9
    assert result["common"]["median_ms"] == 5
    assert result["common"]["n"] == 18
    assert result["after_accepted"] == 2


@pytest.mark.parametrize(
    "path,k,v",
    [
        ("rows", "pid", 0),
        ("rows", "generation", 1),
        ("rows", "seed", 9),
        ("rows", "response", False),
        ("rows", "gap", 1),
        ("rows", "ns", 100),
        ("sessions", "witness", "wrong"),
        ("sessions", "cached", False),
        ("sessions", "pid", 0),
        ("sessions", "physical", 0),
    ],
)
def test_reject_trace_corruption(path, k, v):
    t = trial()
    t[path][6 if path == "rows" else 1][k] = v
    with pytest.raises(ValueError):
        d.validate(t)


def test_publish_every_stream_and_rebuild_metrics():
    import json
    from hashlib import sha256
    from pathlib import Path

    report = json.loads(
        (d.ROOT / "docs/research/quartz-alpha5-20270101/DEADLINE.json").read_bytes()
    )
    assert report["weights"] == d.PIN
    assert sha256(Path(d.__file__).read_bytes()).hexdigest() == report["source"]
    assert sha256(d.ROWS.read_bytes()).hexdigest() == report["panel"]
    assert sha256(report["design"].encode()).hexdigest() == report["design_sha256"]
    assert (
        set(report["streams"])
        == set(report["raw"])
        == {f"{k}-{a}-{i}.json" for k in d.GAMES for a in d.ARMS for i in (0, 1)}
    )
    for game in d.GAMES:
        cases = d.panel(game)
        witnesses = set()
        for arm in d.ARMS:
            runs = []
            for i in (0, 1):
                name = f"{game}-{arm}-{i}.json"
                stream = report["streams"][name]
                assert (
                    sha256((json.dumps(stream, indent=2) + "\n").encode()).hexdigest()
                    == report["raw"][name]
                )
                assert (stream["game"], stream["rep"], stream["arm"]) == (game, i, arm)
                assert (
                    stream["weights"] == d.PIN and stream["binary"] == report["binary"]
                )
                for row, (_, bounds) in zip(stream["rows"], cases, strict=True):
                    legals = [v[0] for v in bounds] if bounds else []
                    assert d.regret(row["action"], bounds, legals) == row["regret"]
                for session in stream["sessions"]:
                    witnesses.add(session["witness"])
                    for frame in session["trace"]:
                        if frame["phase"] == "worker_batch_item":
                            assert frame["weights_sha256"] == d.PIN
                runs.append(stream)
            assert d.summary(runs) == report["results"][game][arm]
        assert len(witnesses) == 1
