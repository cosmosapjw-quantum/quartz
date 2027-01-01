from checkpoint149 import *

p = read(D / "PLAN149.json")
write(
    D / "STOP149.json",
    dict(native={l: dict(choice=None) for l in p["lanes"]}, scope=p["risk"]),
)
commit(
    "C01",
    "Freeze borrowed receipt and decision-directed learning comparisons",
    [
        D / "PLAN149.json",
        D / "STOP149.json",
        D / "plan149.py",
        md("C01.md", p["scope"] + "\n" + p["selector"]),
    ],
)
commit(
    "C02",
    "Map actual selected receipt to borrowed view and paired regret",
    [md("C02.md", p["profile"] + "\n" + p["decision"])],
)
commit(
    "C03",
    "Freeze historical feasibility fit and independent probe scope",
    [md("C03.md", p["historical"] + "\n" + p["allocation"] + "\n" + p["balanced"])],
)
