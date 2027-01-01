import numpy as np
import pytest
from tools.v13 import jan_transfer as j


def test_ipf_identity_and_odds():
    rng = np.random.default_rng(615)
    counts = rng.integers(0, 100, size=(28, 4, 5)) + 0.5
    c = counts / counts.sum(-1, keepdims=True)
    assert np.allclose(j.project(c, counts)[0], c, rtol=1e-13, atol=1e-13)
    law = rng.dirichlet(np.ones(5), size=(28, 4))
    out, meta = j.project(law, counts)
    m = out * counts.sum(-1, keepdims=True)
    assert np.allclose(m.sum(1), counts.sum(1), rtol=1e-12)
    assert np.allclose(m.sum(2), counts.sum(2), rtol=1e-12)

    def odds(x):
        return x[:, :-1, :-1] * x[:, 1:, 1:] / (x[:, :-1, 1:] * x[:, 1:, :-1])

    np.testing.assert_allclose(odds(out), odds(law), rtol=1e-12)
    assert meta["max_rel"] < 1e-12


def test_pooled_distribution_for_uniform_neural():
    k = np.ones((28, 4, 5)) * 0.5
    k[:, 0, 3] += 2
    c, _ = j.project(np.full_like(k, 0.2), k)
    pooled = k.sum(axis=1, keepdims=True) / k.sum(axis=(1, 2), keepdims=True)
    assert np.allclose(c, pooled)
    with pytest.raises(ValueError):
        j.project(c * 0, k)
    with pytest.raises(ValueError):
        j.project(c, k * 0)


def test_minimax_signed_gap():
    for low in range(-4, 5):
        for high in range(low, 5):
            jhat = int((low + high) / 2 > 0)
            regrets = [max(high, 0), max(-low, 0)]
            assert regrets[jhat] == min(regrets)


@pytest.mark.parametrize("mode", ["uniform", "likelihood", "reopen"])
def test_delay_and_censoring(mode):
    rng = np.random.default_rng(310)
    q = rng.uniform(0.01, 0.99, (23, 2, 28))
    mu = rng.uniform(-2, 2, q.shape)
    y = rng.integers(0, 2, size=(23, 2))
    z, w = j.assign(q, mu, lambda i, a: y[i, a], mode)
    ref, h = j.t.run(q, mu, y, mode)
    assert np.array_equal(z, ref)
    assert np.array_equal(w, h)
    changed = y.copy()
    changed[np.arange(len(z)), 1 - z] = 1 - changed[np.arange(len(z)), 1 - z]
    assert np.array_equal(j.assign(q, mu, lambda i, a: changed[i, a], mode)[1], w)
    changed[0, z[0]] = 1 - y[0, z[0]]
    new = j.assign(q, mu, lambda i, a: changed[i, a], mode)[1]
    assert np.array_equal(new[:2], w[:2])
    assert (mode == "uniform") == bool(np.array_equal(new, w))
    seen = []

    def receipt(i, a):
        seen.append((i, a))
        return y[i, a]

    j.assign(q, mu, receipt, mode)
    assert seen == ([] if mode == "uniform" else list(enumerate(z[:-2])))


def test_strict_fold():
    lanes = {
        k: [dict(short={"blocks": 2, "sims_total": 32}, root=k)] for k in j.t.LANES
    }
    donors = j.donors(lanes, "othello")
    assert {r["root"] for r in donors} == {"hex5", "gravity_connect4", "gomoku7"}
    lanes["gravity_connect4"][0]["short"]["sims_total"] = 31
    assert len(j.donors(lanes, "othello")) == 2


def test_level_and_order():
    from tools.v13 import jan_transfer_audit as a

    s = np.array([-0.5, -0.3, -0.1, 0.1])
    g = np.array([0, 0, 1, 1])
    beta = a.offset(s, g)
    assert np.allclose((s + beta).mean(), g.mean())
    assert np.array_equal(np.argsort(s), np.argsort(s + beta))
    assert np.mean((s + beta - g) ** 2) < np.mean((s - g) ** 2)
    with pytest.raises(ValueError):
        a.offset(s, g[:-1])


def test_collision_tiebreak():
    from tools.v13 import jan_transfer_audit as a

    p = np.full((3, 2, 28), 0.5)
    mu = np.ones_like(p)
    ids = np.array([[1, 1], [1, 2], [3, 3]])
    margin = np.array([[-1.0, 0], [-1.0, 0], [0, -1.0]])
    seen = []

    def read(i, z):
        seen.append((i, z))
        return 1

    z, _ = a.trajectory(p, mu, ids, margin, read, True)
    assert list(z) == [1, 0, 0]
    assert seen == [(0, 1)]


def test_fixed_records():
    from pathlib import Path
    import json
    from tools.v13 import jan_transfer_audit as a

    path = Path(__file__).resolve().parents[1] / "docs/research/quartz-20270101"
    base = path / "TRANSFER.json"
    first = json.loads(base.read_text())
    second = json.loads((path / "TRANSFER_LEVEL.json").read_text())
    assert first["source"] == j.t.digest(Path(j.__file__))
    assert second["source"] == j.t.digest(Path(a.__file__))
    assert second["primary"] == j.t.digest(base)
    for study in (first, second):
        assert (
            not study["eligible_for_confirmation"] and not study["eligible_for_release"]
        )
        for name, lanes in study["results"].items():
            assert sum(z["n"] for z in lanes.values()) == 1478
            assert study["total"][name] == (
                j.aggregate(lanes) if study is first else a.summarize(lanes)
            )
            for lane, data in lanes.items():
                for x in data["results"].values():
                    assert len(x["chosen"]) * 2 == data["n"] and set(x["chosen"]) <= {
                        "0",
                        "1",
                    }
                if study is second:
                    assert (
                        data["results"]["centered"]["chosen"]
                        == data["results"]["kt_neural"]["chosen"]
                    )
                    for tag in ("kt", "kt_neural", "minimax", "projected"):
                        assert (
                            data["results"][tag]["chosen"]
                            == first["results"][name][lane]["results"][tag + "_reopen"][
                                "chosen"
                            ]
                        )
    assert second["total"]["Gen2-174"]["kt_neural"]["negative"] == 1478
    assert second["total"]["Combo171"]["kt_neural"]["negative"] == 1466
    z = second["total"]["Gen2-174"]
    assert z["kt_tie"]["regret"] < z["kt"]["regret"]
    assert z["kt_tie_swapped"]["regret"] > z["kt_swapped"]["regret"]
