from tools.v13.proto_match import record


def test_record():
    r = record([1, 2], dict(nodes=3, ns=12, bounds=[[3, -1, 1]]))
    assert r == dict(a=2, nodes=3, ns=12, table=[[3, -1, 1]], lost=False)
