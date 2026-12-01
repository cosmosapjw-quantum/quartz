"""Prospective NN families, selected without evaluator calls or outcome filtering."""
from paths103 import *
import collections as C
import gzip
import random
import live95 as old
import fit_neural100 as fit

P100 = D.parent / "quartz_origin100_divergent_20261201"

def valid(h):
    return (isinstance(h, list) and len(h) >= 4 and len(h) % 2 == 0
            and all(type(a) is int and 0 <= a < 49 for a in h))

def main():
    assert not (D / "NN_PLAN103.json").exists()
    development, provenance = fit.data()
    families = set(read(P100 / "TRAIN_FAMILIES100.json")["families"])
    boards, locks = set(), {}
    def add(h):
        if valid(h):
            families.add(fit.canonical(h))
            boards.add(tuple(old.family(h)))
    for r in development:
        add(r["history"])
    patterns = ("quartz_*/PLAN*.json", "quartz_*/NN_PLAN*.json",
                "quartz_*/RAPFI_PLAN*.json", "quartz_*/A1_PLAN*.json",
                "quartz_*/HISTORY_PLAN*.json")
    for f in sorted({p for pat in patterns for p in D.parent.glob(pat)}):
        if f.parent == D:
            continue
        z = read(f)
        if not isinstance(z, dict):
            continue
        jobs = z.get("jobs", [])
        if isinstance(jobs, dict):
            jobs = [j for a in jobs.values() if isinstance(a, list) for j in a]
        jobs = (jobs if isinstance(jobs, list) else []) + z.get("nn", [])
        before = len(families), len(boards)
        for j in jobs:
            if isinstance(j, dict):
                add(j.get("opening", j.get("history", j.get("h", []))))
        if before != (len(families), len(boards)):
            locks[str(f)] = sha(f)
    for run in ("quartz_origin100_divergent_run_20261201", "quartz_origin101_native_run_20261201","quartz_origin102_information_run_20261201"):
        for f in sorted((ROOT.parent / run / "evidence").glob("NN*.jsonl.gz")):
            locks[str(f)] = sha(f)
            with gzip.open(f, "rt") as handle:
                for line in handle:
                    g = json.loads(line)
                    add(g["job"]["opening"])
                    for row in g["rows"]:
                        add(row["history"])
    for j in read(D/"CAL_PLAN103.json")["jobs"]:
        h=j["history"];families.add(fit.canonical(h));boards.add(tuple(old.family(h)))
    locks[str(D/"CAL_PLAN103.json")]=sha(D/"CAL_PLAN103.json")
    before = dict(first4=len(families), boards=len(boards))
    seenf, seenb = set(families), set(boards)
    rng, jobs, rejects = random.Random(2026120110301), [], C.Counter()
    for i in range(24):
        stratum = "early" if i < 12 else "mid" if i < 20 else "proof"
        for attempt in range(100000):
            if stratum == "proof":
                dy, dx = rng.choice([(0,1),(1,0),(1,1),(1,-1)])
                runs = [[7*(y+t*dy)+x+t*dx for t in range(5)]
                        for y in range(7) for x in range(7)
                        if all(0 <= y+t*dy < 7 and 0 <= x+t*dx < 7 for t in range(5))]
                line = rng.choice(runs)
                missing = rng.randrange(5)
                black = [a for k,a in enumerate(line) if k != missing]
                rng.shuffle(black)
                white = rng.sample([a for a in range(49) if a not in line], 4)
                h = [a for pair in zip(black, white) for a in pair]
            else:
                h = rng.sample(range(49), 4 if stratum == "early" else (12 if i % 2 == 0 else 16))
            if any(old.outcome(h[:k]) is not None for k in range(1, len(h)+1)):
                rejects["terminal"] += 1
                continue
            wins = [a for a in range(49) if a not in h and old.outcome(h+[a]) == 1]
            if stratum == "proof" and not wins:
                rejects["proof"] += 1
                continue
            f, b = fit.canonical(h), tuple(old.family(h))
            if f in seenf or b in seenb:
                rejects["family_or_board"] += 1
                continue
            break
        else:
            raise RuntimeError(("family generation exhausted", i))
        seenf.add(f)
        seenb.add(b)
        jobs.append(dict(id=i, opening=h, family=f, board_family=list(b), stratum=stratum,
                         primary=stratum != "proof", immediate_wins=wins,
                         color_order=rng.sample([1,-1],2), split="ARENA"))
    assert len({j["family"] for j in jobs}) == 24
    assert not {j["family"] for j in jobs} & families
    assert not {tuple(j["board_family"]) for j in jobs} & boards
    parent = read(P101 / "PLAN101.json")
    out = dict(nn=jobs, models=parent["models"], nn_arms=[
        "PAID_PRIOR", "ANCH_PRIOR", "FIXED_DIFF", "FIXED_FULL", "KG_DIFF", "KG_FULL"],
        workers=3, price_nn=.01, bootstrap_draws=8192, bootstrap_seed=2026120110371,
        bootstrap_generator="random.Random(seed).expovariate(1), normalize each family-weight row",
        primary_nn_families=list(range(20)), structural_nn_families=list(range(20,24)),
        planned_games=936, rules="7x7 freestyle win4", baseline="B32",
        scope="Twenty primary families and four proof structural families; checkpoints and roles clustered.")
    write(D / "NN_PLAN103.json", out)
    write(D / "NN_FAMILY_EXCLUSION103.json", dict(prior_counts=before, prior_locks=locks,
        training_provenance=provenance, training_families_sha=sha(P100 / "TRAIN_FAMILIES100.json"),
        canonical_first4="fit_neural100.canonical; conservative uncolored D4 first4",
        canonical_board="live95.family; colored fullboard D4",
        rejects=dict(rejects), new_families=24, primary=20, structural=4,
        overlap_first4=0, overlap_board=0, evaluator_calls=0, source_sha=sha(__file__)))
    print("NN_PLAN103", sha(D/"NN_PLAN103.json"), before, dict(rejects), flush=True)

if __name__ == "__main__":
    main()
