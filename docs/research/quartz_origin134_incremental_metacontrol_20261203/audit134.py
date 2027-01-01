from checkpoint134 import *
import collections as C, statistics
from experiment134 import sem, check, compact, e

sys.path.insert(0, str(ROOT / "scripts/research"))
from quartz_mutation_harness_v4 import record_cost, next_candidates


def replay():
    result = {}
    for split in ("dev", "arena", "timing"):
        raw = RUN / f"{split}134.jsonl"
        summary = read(
            D
            / (
                f"SUMMARY_{split.upper()}134.json"
                if split != "timing"
                else "TIMING134.json"
            )
        )
        assert sha(raw) == summary["raw_sha"]
        memories = {}
        tot = C.Counter()
        family_data = {}
        last = {}
        for line in raw.open():
            x = json.loads(line)
            f = x["family"]
            h = x["h"]
            rr = x["results"]
            budget = x.get("budget", 32)
            if split != "timing":
                if f in last:
                    assert h == last[f]
                last[f] = h + [rr["B"][0]["best"]]
            for a, (z, ct) in rr.items():
                check(z, a)
                assert sem(z) == sem(rr["B"][0])
                if split == "timing":
                    m = {}
                else:
                    m = memories.setdefault((f, a, len(h) % 2), {})
                c = e.verify(h, z, "W", budget, m)
                c.update(compact(z))
                assert dict(c) == ct, (split, f, h, a)
                tot["receipts"] += 1
                tot["nn"] += c["physical"]
                tot["logical_proof"] += c["logical133"]
                tot["fresh_proof"] += c["extra_queries"]
                tot["bound_checks"] += c["bound_checks"]
                tot["path_checks"] += c["path_checks"]
                if split == "timing":
                    family_data.setdefault(f, {}).setdefault(a, C.Counter()).update(c)
            tot["prefixes"] += 1
        if split == "timing":
            assert family_data == summary["families"]
        else:
            for g in summary["games"]:
                assert (
                    last[g["family"]] == g["history"]
                    and e.terminal(g["history"]) == g["result"]
                )
            assert tot["prefixes"] == summary["moves"]
        result[split] = dict(tot)
    return result


def run():
    audited = replay()
    arena = read(D / "SUMMARY_ARENA134.json")
    timing = read(D / "TIMING134.json")
    plan = read(D / "PLAN134.json")
    p = D / "MATHHARNESS134.json"
    w = read(p)
    old = read(
        ROOT
        / "docs/research/quartz_origin133_graph_obligation_20261203/MATHHARNESS133.json"
    )
    assert w["bank"] == old["bank"] and w["seq133_proposal"] == old["seq133_proposal"]
    regime = dict(
        model_sha=plan["model_sha"],
        rules="free7-connect4-alternating-terminal-first",
        nn_cap=[16, 32, 64],
        proof_logical_cap=16,
        policy_epoch="origin134-cost-only",
        cohort="timing134",
    )
    assert record_cost(w, regime, timing["families"], timing["raw_sha"])
    assert not record_cost(w, regime, timing["families"], timing["raw_sha"])
    write(p, w)
    nxt = next_candidates(w, arena, timing)
    write(
        D / "NEXT_MUTATIONS134.json",
        dict(
            candidates=nxt,
            source_hashes={
                q: sha(D / q) for q in ("SUMMARY_ARENA134.json", "TIMING134.json")
            },
            scope="priorities are exploratory design, not measured speedup",
        ),
    )

    def ratios(t):
        b = t["B"]
        return {
            a: {
                k: x[k] / b[k]
                for k in ("cpu_ms", "wall_ms", "planner_ns", "probe_ns", "loop_ns")
                if b[k] > 0
            }
            for a, x in t.items()
        }

    out = dict(
        audited=audited,
        arena_ratios=ratios(arena["totals"]),
        first_ratios=ratios(timing["first"]),
        repeat_ratios=ratios(timing["repeat"]),
        weight_before=w["seq134_proposal"]["events"][-1]["prior"],
        weight_after=w["seq134_proposal"]["masses"],
        credited=len(w["seq134_proposal"]["credited"]),
        findings=[
            "Index lookup halves probe wall but eagerly maintains tens of thousands of entries; whole request CPU not reduced. H planner modest effect, invalidation overhead not independently timed; keep both experimental. No measured speedup/strength promotion.",
            "Current environment switch scoped to mode18; strict graph identity and visit accounting unchanged, old baseline 23 prefixes matched. Independent Python eager reference validates traces, exact bounds and work. Lazy global count intentionally not target-specific.",
            "No native subagent capability; offline replay is independent implementation, not fresh-model review. Whole process CPU coarse, no thread-CPU measurement. No P2 confirmation.",
        ],
    )
    write(D / "AUDIT134.json", out)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    run()
