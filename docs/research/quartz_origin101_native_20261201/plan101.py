"""Frozen fresh-family plan for native Origin101; no evaluator queries."""
from paths101 import *
import gzip
import random
import live95 as old
import fit_neural100 as fit

def rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as handle:
        return [json.loads(line) for line in handle]

def valid_nn(h):
    return isinstance(h, list) and len(h) >= 4 and len(h) % 2 == 0 and all(type(a) is int and 0 <= a < 49 for a in h)

def main():
    assert not (D / "PLAN101.json").exists()
    parent = read(P100 / "PLAN100.json")
    development, provenance = fit.data()
    prior_family = set(read(P100 / "TRAIN_FAMILIES100.json")["families"])
    prior_board = set()
    source_locks = {}
    for row in development:
        h = row["history"]
        prior_family.add(fit.canonical(h))
        prior_board.add(tuple(old.family(h)))
    def add(h):
        if valid_nn(h):
            prior_family.add(fit.canonical(h))
            prior_board.add(tuple(old.family(h)))
    patterns = ("quartz_*/PLAN*.json", "quartz_*/RAPFI_PLAN*.json",
                "quartz_*/A1_PLAN*.json", "quartz_*/HISTORY_PLAN*.json")
    prior_rap = set(old.rf.e.historical()[0])
    for f in sorted({p for pattern in patterns for p in D.parent.glob(pattern)}):
        if f.parent == D:
            continue
        z = read(f)
        if not isinstance(z, dict):
            continue
        jobs = z.get("jobs", [])
        if isinstance(jobs, dict):
            jobs = [j for value in jobs.values() if isinstance(value, list) for j in value]
        if not isinstance(jobs, list):
            jobs = []
        jobs = jobs + (z.get("nn", []) if isinstance(z.get("nn"), list) else [])
        before = (len(prior_family), len(prior_board), len(prior_rap))
        for job in jobs:
            if isinstance(job, dict):
                h = job.get("opening", job.get("history", job.get("h", [])))
                add(h)
                if isinstance(h, list) and len(h) == 6 and all(type(a) is int and 0 <= a < 225 for a in h) and isinstance(job.get("family"), str):
                    prior_rap.add(old.rf.e.family(h))
        for job in z.get("rapfi", []) if isinstance(z.get("rapfi"), list) else []:
            if isinstance(job, dict):
                h = job.get("opening", [])
                if len(h) == 6:
                    prior_rap.add(old.rf.e.family(h))
        if before != (len(prior_family), len(prior_board), len(prior_rap)):
            source_locks[str(f)] = sha(f)
    for f in sorted((ROOT.parent / "quartz_origin100_divergent_run_20261201/evidence").glob("NN100_*.jsonl.gz")):
        source_locks[str(f)] = sha(f)
        for g in rows(f):
            add(g["job"]["opening"])
            for row in g["rows"]:
                add(row["history"])
    prior_counts = dict(nn_family=len(prior_family), nn_board=len(prior_board), rapfi=len(prior_rap))
    seen_family = set(prior_family)
    seen_board = set(prior_board)
    rng = random.Random(2026120110101)
    nn = []
    rejects = {"terminal": 0, "family": 0, "board": 0, "proof": 0}
    for index in range(24):
        stratum = "early" if index < 8 else "mid" if index < 16 else "proof"
        for attempt in range(100000):
            if stratum == "proof":
                direction = rng.choice([(0, 1), (1, 0), (1, 1), (1, -1)])
                runs = [[7*(r+t*direction[0])+c+t*direction[1] for t in range(5)]
                        for r in range(7) for c in range(7)
                        if all(0 <= r+t*direction[0] < 7 and 0 <= c+t*direction[1] < 7 for t in range(5))]
                line = rng.choice(runs)
                missing = rng.randrange(5)
                black = [a for j,a in enumerate(line) if j != missing]
                rng.shuffle(black)
                white = rng.sample([a for a in range(49) if a not in line], 4)
                h = [a for pair in zip(black, white) for a in pair]
            else:
                length = 4 if stratum == "early" else (12 if index % 2 == 0 else 16)
                h = rng.sample(range(49), length)
            if any(old.outcome(h[:k]) is not None for k in range(1, len(h)+1)):
                rejects["terminal"] += 1
                continue
            wins = [a for a in range(49) if a not in h and old.outcome(h+[a]) == 1]
            if stratum == "proof" and not wins:
                rejects["proof"] += 1
                continue
            f = fit.canonical(h)
            b = tuple(old.family(h))
            if f in seen_family:
                rejects["family"] += 1
                continue
            if b in seen_board:
                rejects["board"] += 1
                continue
            break
        else:
            raise RuntimeError(("failed to generate family", index, rejects))
        seen_family.add(f)
        seen_board.add(b)
        nn.append(dict(id=index, opening=h, family=f, board_family=list(b),
                       stratum=stratum, primary=stratum!="proof",
                       immediate_wins=wins, color_order=rng.sample([1, -1], 2),
                       split="ARENA"))
    rapfi = []
    for index in range(16):
        for attempt in range(100000):
            row, col = rng.randrange(4,11), rng.randrange(4,11)
            h = rng.sample([15*r+c for r in range(row-2,row+3) for c in range(col-2,col+3)], 6)
            f = old.rf.e.family(h)
            if f not in prior_rap and old.rf.e.replay(h, "freestyle")[2] is None:
                break
        else:
            raise RuntimeError("Rapfi family exhaustion")
        prior_rap.add(f)
        rapfi.append(dict(id=index, opening=h, family=f, seed=rng.randrange(2**63),
                          color_order=rng.sample([1,-1],2), split="ARENA"))
    assert len({j["family"] for j in nn}) == 24
    assert not ({j["family"] for j in nn} & prior_family)
    assert not ({tuple(j["board_family"]) for j in nn} & prior_board)
    out = dict(nn=nn, rapfi=rapfi, models=parent["models"], nn_reference_binary=parent["nn_reference_binary"],
               rapfi_binary=parent["rapfi_binary"], rapfi_assets=parent["rapfi_assets"],
               nn_arms=["COMPACT_GEOM","PAID_PRIOR","PC_ADD","PC_JOINT"],
               rapfi_arms=["D100","H50","D50","BROAD4"], workers=3, price_nn=.01, price_rapfi=.002,
               bootstrap_draws=8192, bootstrap_seed=2026120110171,
               primary_nn_families=[j["id"] for j in nn if j["primary"]],
               structural_nn_families=[j["id"] for j in nn if not j["primary"]],
               scope="Frozen native head; 16 early/mid strength families, 8 proof structural families. Same evaluators, mirrored roles; no outcome refit.")
    write(D/"PLAN101.json", out)
    write(D/"FAMILY_EXCLUSION101.json", dict(prior_counts=prior_counts, prior_locks=source_locks,
          training_provenance=provenance, train_family_file=sha(P100/"TRAIN_FAMILIES100.json"),
          canonical_first4="fit_neural100.canonical uncoloredD4 conservative training family",
          canonical_board="old.family fullboard D4 preserving colors; histories conservatively grouped",
          rejects=rejects, new_nn=24, new_rapfi=16, primary_nn=16, structural_nn=8,
          nn_first4_overlap=0, nn_board_overlap=0, evaluator_calls=0, script_sha256=sha(Path(__file__))))
    print("PLAN101", len(nn), len(rapfi), prior_counts, rejects, sha(D/"PLAN101.json"), flush=True)

if __name__ == "__main__":
    main()
