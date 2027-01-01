import pytest
from tools.v13 import a4_root as r

K = "gravity_connect4"
H = [0, 1, 5, 3, 5, 1, 5, 4]


def replay():
    return dict(
        chosen_idx=5,
        gq4=dict(
            skipped=True,
            first=5,
            mode="veto",
            probes_count=0,
            proof=dict(
                nodes=133,
                bounds=[
                    [0, -1, -1],
                    [1, -1, -1],
                    [2, -1, 1],
                    [3, -1, -1],
                    [4, -1, -1],
                    [5, 1, 1],
                    [6, -1, -1],
                ],
            ),
        ),
    )


def test_real_intervals():
    roots = r.Roots()
    result = roots.admit(K, H, replay(), sent=r.key(K, H))
    assert result == r.Proof(5, 1, 1, 133)
    assert roots.get(K, H) == result
    roots.expire()
    assert roots.get(K, H) is None


def test_hash_collision(monkeypatch):
    class Collision(tuple):
        def __hash__(self):
            return 1

    key = r.key
    monkeypatch.setattr(r, "key", lambda k, m: Collision(key(k, m)))
    roots = r.Roots()
    roots.admit(K, H, replay(), sent=r.key(K, H))
    assert roots.get(K, H[::-1]) is None
    assert roots.get("hex5", H) is None
    assert roots.get(K, H + [6]) is None
    assert roots.get(K, H).action == 5
    with pytest.raises(ValueError):
        roots.get(K, [False] + H[1:])


@pytest.mark.parametrize("change", ["chosen", "skip", "bound", "missing", "identity"])
def test_reject(change):
    z = replay()
    history = H[:]
    if change == "chosen":
        z["chosen_idx"] = 3
    if change == "skip":
        z["gq4"]["skipped"] = False
    if change == "bound":
        z["gq4"]["proof"]["bounds"][0][2] = 0
    if change == "missing":
        z["gq4"]["proof"]["bounds"].pop()
    if change == "identity":
        history[0] = 6
    cache = r.Roots()
    with pytest.raises(ValueError):
        cache.admit(K, history, z, sent=r.key(K, H))
    assert cache.get(K, history) is None


def test_only_dominance_and_first_tie():
    assert r.decide([(0, -1, 1), (1, -1, 1)]) is None
    assert r.decide([(0, -1, 1), (1, -1, -1)]) == (0, -1, 1)
    assert r.decide([(0, -1, -1), (1, -1, -1)]) == (0, -1, -1)
    assert r.decide([(0, -1, -1), (1, 0, 0)]) == (1, 0, 0)
    assert r.decide([(1, 1, 1), (3, 1, 1)]) == (1, 1, 1)
