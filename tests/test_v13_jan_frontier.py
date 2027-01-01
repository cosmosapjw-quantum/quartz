from fractions import Fraction as F
from tools.v13 import jan_frontier as f


def test_price_comparison():
    both = f.compute()
    a, b = both["Gen2-174"], both["Combo171"]
    assert a["nonempty"] and a["lower"] == "4/145" and a["upper"] == "2/35"
    assert not b["nonempty"] and b["lower"] == "6/121" and b["upper"] == "9/199"
    assert (
        F(b["references"]["rank"]["total"]) < 21 < F(b["references"]["rank"]["by_lane"])
    )
    assert F(b["references"]["likelihood"]["by_lane"]) < 21
    assert all(
        F(r["total"]) > 20 and F(r["by_lane"]) > 20 for r in a["references"].values()
    )
