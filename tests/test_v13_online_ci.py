from tools.v13 import online_ci as c
import pytest


def test_fail_unknown():
    for x in ["error: unreadable", "Bad input: f.py", "Would reformat: ../unsafe.py"]:
        with pytest.raises(ValueError):
            c.classify(x)
    assert c.classify("Would reformat: a.py\n1 file would be reformatted") == (
        ["a.py"],
        [],
    )
    assert c.classify("error: Failed to parse a.py:15:6: invalid line") == (
        [],
        ["a.py"],
    )


def test_no_source_rewrite():
    s = b'if True:\n   a=1;match=q["best_debug"]\n'
    assert c.check_syntax(s)
    with pytest.raises(ValueError):
        c.check_syntax(b"pass")
