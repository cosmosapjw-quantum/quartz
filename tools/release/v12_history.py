"""Build the C14 correction overlay and sample exploratory descendants."""

import json
import random
from pathlib import Path

from tools.release.v12_evidence import FAILED, digest, fold, require, withdrawals


def generate(root: Path, output: Path, seed: int):
    from tools.quartz174.mutate import (
        compute_clone_normalized_mathharness_weights,
        DOC173,
    )

    lines = (root / "history.jsonl").read_bytes().splitlines(keepends=True)
    raw = (root / "cands/gpu_ab_c14_vs_v110.json").read_bytes()
    gpu = json.loads(raw)
    go = gpu["lanes"]["go9_cn"]
    require(go["compared"] == 64 and len(go["mismatches"]) == 26, "wrong GPU evidence")
    history = {r["tag"]: r for r in map(json.loads, lines)}
    require(
        {k for k, v in history.items() if v["sha256"] == gpu["cand"]["sha256"]}
        == FAILED,
        "withdrawal targets",
    )
    events = withdrawals(lines, digest(raw))
    path = output / "withdrawals.jsonl"
    with path.open("x") as out:
        for event in events:
            print(json.dumps(event), file=out)
    accepted_cpu = fold(
        lines, list(map(json.loads, path.read_text().splitlines())), digest(raw)
    )
    repaired = history["c14r"]["sha256"]
    require(
        repaired == history["c14r_vs_v110"]["sha256"]
        and repaired != gpu["cand"]["sha256"],
        "repair identity",
    )
    with (output / "events.jsonl").open("x") as journal:
        for event in events:
            print(json.dumps(event), file=journal)
        prev = events[-1]["event_id"]
        for subject, kind, reason, sources in [
            ("opt:C14R", "PROPOSED", "574ea560 restored the seven-slot ring", ["c14r"]),
            (
                "opt:C14R",
                "EVALUATED",
                "CPU only. GPU visit parity still requires new evidence",
                ["c14r", "c14r_vs_v110"],
            ),
            (
                "opt:gpu_ab:*",
                "SUPERSEDED",
                "Legacy comparisons omit visit distributions",
                ["c14_vs_v110", "c14r_vs_v110"],
            ),
        ]:
            refs = [
                digest(line) for line in lines if json.loads(line)["tag"] in sources
            ]
            event = dict(
                prev=prev,
                ts_utc=events[0]["ts_utc"],
                subject=dict(
                    kind="evaluation" if kind == "SUPERSEDED" else "candidate",
                    id=subject,
                ),
                type=kind,
                refs=refs,
                reason=reason,
                evidence=[dict(path="history.jsonl", sha256=h) for h in refs],
            )
            prev = digest(
                json.dumps(event, sort_keys=True, separators=(",", ":")).encode()
            )
            event["event_id"] = prev
            print(json.dumps(event), file=journal)
    old, new = (
        compute_clone_normalized_mathharness_weights(convergence=v)[
            "clone_normalized_weights"
        ]
        for v in (False, True)
    )
    # Do not transfer a bundled optimization's gain to individual operators.
    # Select a CPU-replay parent only. GPU equivalence remains unverified.
    parents = sorted(
        [k for k, ok in accepted_cpu.items() if ok and k.endswith("_vs_v110")],
        key=lambda k: history[k]["prod_instructions_ratio"],
    )
    require(parents and not FAILED.intersection(parents), "no eligible CPU parent")
    rows = [
        json.loads(line)
        for line in (DOC173 / "descendants173.jsonl").read_text().splitlines()
    ]
    rng = random.Random(seed)
    candidates = []
    for op in rng.choices(list(new), weights=list(new.values()), k=32):
        group = sorted({r["signature"] for r in rows if r["operator"] == op})
        sig = rng.choice(group)
        r = next(r for r in rows if r["signature"] == sig and r["operator"] == op)
        candidates.append(
            dict(
                operator=op,
                signature=sig,
                mask=r["mask"],
                queries=r["queries"],
                parent=r["parent"],
                cpu_comparator=rng.choice(parents),
            )
        )
    result = dict(
        seed=seed,
        before=old,
        after=new,
        cpu_only=accepted_cpu,
        gpu_rewards={},
        eligibility="exploratory only; legacy runs lack visits",
        proposals=candidates,
        ranks={
            k: [i for i in sorted(w, key=w.get, reverse=True)]
            for k, w in [("old", old), ("corrected", new)]
        },
    )
    with (output / "weights.json").open("x") as out:
        json.dump(result, out, indent=2)


if __name__ == "__main__":
    import sys

    generate(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
