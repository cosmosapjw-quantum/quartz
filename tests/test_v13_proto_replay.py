import pytest
from tools.v13.proto_replay import verify_probes


def test_probe_substitution():
    a = [dict(a=7, table=[[1, -1, 1]])]
    verify_probes(a, [[7, 2, [[1, -1, 1]]]], [])
    for z in ([], [[7, 3, [[1, 1, 1]]]], [[8, 2, [[1, -1, 1]]]]):
        with pytest.raises(ValueError):
            verify_probes(a, z, [])
    verify_probes(a, [], [[7, -1, -1]])
