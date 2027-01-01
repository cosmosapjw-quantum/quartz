from checkpoint133 import *


def st(i, title, body, files=()):
    f = md(f"C{i:02d}.md", body)
    credit(f"C{i:02d}_contract", {}, 0)
    commit(f"C{i:02d}", title, [f, *files])


p = read(D / "PLAN133.json")
assert sum(map(len, p["panels"].values())) == 34
st(
    1,
    "Freeze baseline, cohorts and hard resource caps",
    """M131 and S132 exact memory controls, G132 previous calibrated acquisition. P/M and Z/S pruning only; C/P cold graph-ranked proof; W/C warm vs cold; L/W graph descent vs warm; L/P and L/G combined secondary (G has different proof cap32, not same total cost). Same X1, actual B32 physical NN cap+root, proof cap16 logical online. 4 dev and12 arena families, 12 shadow and6 timing. 56+168 direct paired games, shadow and timing separate. No formal NI or evaluator population claim.""",
    [D / "PLAN133.json", D / "plan133.py"],
)
st(
    2,
    "Map exact facts and query accounting",
    """Controller register stores immutable original tactical tag; current derived bounds separate. Memory131 retains certs and orbit aliases. Frontier119::with_cache121 reuses actual deterministic classifier result or stronger exact sound value; counts logical hits/misses. Warm seed uses only current graph descendants by coloured masks; no root scalar shortcut. Graph min/sum and reverse cone at selected candidate only, never write hypothetical values to real ctrl. Prior modes unchanged semantically.""",
)
st(
    3,
    "Specify native graph path and independent replay",
    """Top two viable unknown root actions; compare each allowed endpoint by robust root headroom/structural work. Follow min OR / largest outstanding AND, deterministic child key. Hypothetical leaf effect includes DAG reverse ancestors, skip contradictory completions. L uses directed leaf when a compatible outcome reduces root action widths, otherwise W. W and C same root plan at common prefix. Native proof returns actual interval and cost; refine sidecar only, never fabricate N/W. Prune before memory lookup on noncert request; receipt exact removed cert keys, counts, aliases. Python verifier computes graph need and cone via full closure; reruns each native local proof, seeded memo or cold, checks physical counts and trace, final bounds and imports/exports. Shadow clones controller, not engine, with C/W/L on same state. Cost regression use measured per-probe wall ns and request CPU separately, heldout family split. No cost-calibrated runtime policy claim.""",
)
st(
    4,
    "Prepare focused red and bounded experiment execution",
    """Actual native regression RED before containment implementation, dedicated cargo target, existing venv, CPU serial. Training not repeated on weak evaluator. V3 typed arena credit normalizes proof per move by cap16 (not zero-vs-positive saturation), separate physical/CPU/graph work, deterministic semantic family dedup excluding timing noise, one primary contrast per candidate. Preserve v2 evidence and stage snapshots; no source/branch deletion outside own duplicate bundles.""",
    [D / "coding_start133.py"],
)
