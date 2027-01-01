from pathlib import Path
import pytest
from tools.v13 import paid_deadline as d


def test_implementation_with_fixed_monotonic_clock(tmp_path):
    d.compile_and_run(Path(tmp_path))


def test_wire_mutations():
    record = d.fixture()
    d.audit(record, True)
    for path, value in [
        (("wire", 0, "dl_ns"), 1),
        (("wire", 1, "dl_ns"), 0),
        (("wire", 1, "dl_ns"), record["wire"][1]["dl_ns"] - 1250000),
        (("wire", 1, "seq"), 3),
        (("response", "budget_reserve_us"), 0),
        (("response", "request_deadline_miss"), True),
    ]:
        row = d.fixture()
        target = row
        for k in path[:-1]:
            target = target[k]
        target[path[-1]] = value
        with pytest.raises(ValueError):
            d.audit(row, True)


def test_no_optional_call_requires_explicit_accounting():
    r = d.fixture()
    r["wire"].pop()
    r["response"]["gpu_blocks"] = 1
    with pytest.raises(ValueError):
        d.audit(r, False)
    r["response"]["optional_skipped"] = 1
    d.audit(r, False)
    with pytest.raises(ValueError):
        d.audit(r, True)
