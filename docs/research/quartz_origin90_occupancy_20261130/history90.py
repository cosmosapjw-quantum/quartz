"""Read-only recomputation of Origin90 proposal credits. Parent may integrate in C5.
Source: Origin89 history89.py; actual equivalent inline calculation completed.
This script emits JSON only. It never mutates the repository or updates NN weights.
"""
import argparse, importlib, json, math, sys
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repository", type=Path, nargs="?", default=Path(__file__).resolve().parents[3])
    ap.add_argument("--children", type=int, default=6)
    args = ap.parse_args()
    d = args.repository.resolve() / "docs/research/quartz_origin89_native_20261130"
    sys.path.insert(0, str(d))
    from paths89 import P88, P87, P86, P85, P84, P83, read, sha
    from history83 import rawhist, reduced, utility, weighted_mean, GENES
    from ga_ops89 import _lexicase, _cross, _mutate
    import random
    rr, sources = rawhist()
    for o, p in [(83,P83),(84,P84),(85,P85),(86,P86),(87,P87),(88,P88),(89,d)]:
        rd = importlib.import_module(f"data{o}").rows
        for split in ("TRAIN","CAL","TEST"):
            sources[str((p/f"{split}_LOCK.json").relative_to(args.repository.resolve()))] = sha(p/f"{split}_LOCK.json")
            rr.extend((o,r) for r in rd(split,p))
    xs = [reduced(r,o) for o,r in rr]
    plan = read(d/"PLAN89.json")
    arms = plan["arms"]
    ids = [a for a in sorted(arms) if a.startswith(("G","M","REVIVE_"))]
    weights = {}
    for gene in GENES:
        credit = []
        for r in xs:
            yes = [utility(r["arms"][a]) for a in ids if a in r["arms"] and gene in arms[a]["genes"]]
            no = [utility(r["arms"][a]) for a in ids if a in r["arms"] and gene not in arms[a]["genes"]]
            if yes and no:
                credit.append((r["family"],sum(yes)/len(yes)-sum(no)/len(no)))
        mu,n = weighted_mean(credit)
        shrunk = mu*n/(n+8)
        weights[gene] = dict(mean=mu,families=n,shrunk=shrunk,multiplicity=max(1,min(32,round(8*math.exp(max(-2,min(2,shrunk/.05)))))))
    bank = [g for g in GENES for _ in range(weights[g]["multiplicity"])]
    inputs = []
    for a in ids:
        scores = []
        for seed in plan["seeds"]:
            for geometry in ("central","whole"):
                mu,n = weighted_mean((r["family"],utility(r["arms"][a])) for r in xs if r["seed"]==seed and r["geometry"]==geometry and a in r["arms"])
                assert n
                scores.append(round(1e6*mu*n/(n+4)))
        inputs.append([a,arms[a]["genes"],scores])
    pop = [a[1] for a in inputs]
    scores = {i:a[2] for i,a in enumerate(inputs)}
    identity = {tuple(a[1]):a[0] for a in inputs}
    assert len(identity)==len(inputs)
    used = set(identity)
    rng = random.Random(2026113090)
    children = []
    for low in sorted(inputs,key=lambda a:(sum(a[2]),a[0]))[:args.children]:
        for attempt in range(1,2001):
            partner = _lexicase(pop,scores,rng)
            genes = _mutate(_cross(low[1],partner,rng,7),rng,bank,7)
            if tuple(genes) not in used and set(genes)&(set(low[1])-{"DUAL"}):
                used.add(tuple(genes))
                children.append(dict(id=f"M90_{len(children)}",parents=[low[0],identity[tuple(partner)]],genes=genes,attempt=attempt))
                break
        else:
            raise RuntimeError(f"no novel inherited child from {low[0]}")
    out = dict(roots=len(xs),families=len({r["family"] for r in xs}),native_labels=sum(len(r["arms"]) for r in xs),native_parents=len(ids),weights=weights,inputs=inputs,children=children,sources=sources,source=sha(d/"history89.py"),ga=sha(d/"ga_ops89.py"),seed=2026113090)
    assert (out["roots"],out["families"],out["native_labels"],out["native_parents"])==(1282,330,108066,100)
    target=Path(__file__).resolve().parent
    proof=read(target/"MATHHARNESS90.json")
    for gene,value in weights.items():
        for key in ("mean","shrunk"):
            assert abs(value[key]-proof["cumulative"]["weights"][gene][key])<1e-14,(gene,key)
        assert value["multiplicity"]==proof["cumulative"]["weights"][gene]["multiplicity"]
    out.update(archive_sha256=proof["archive"]["sha256"],original_ga_sha256=proof["original_ga_sha256"],operator_extract_sha256=proof["extracted_ga_sha256"],weight_reference=sha(target/"MATHHARNESS90.json"),script=sha(Path(__file__)))
    (target/"GA90.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print("GA90",out["roots"],out["families"],out["native_labels"],out["native_parents"],"children",children,flush=True)

if __name__=="__main__":
    main()
