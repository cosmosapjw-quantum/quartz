"""Validate instrumentation, virtual equality and bounds from an engine-drop replay."""

from itertools import product
from pathlib import Path
import json
import sys

from . import jan_drop as run
from . import jan_latency as base
from .jan_latency_audit import outside_search
from .dev_replay import A, B, DEV, GAMES, digest, require, verify


def sequence(rows, n):
    expected = product((0, 1), ("virtual", "wall"), range(2), range(n))
    for r, (s, c, i, j) in zip(rows, expected, strict=True):
        require(
            (r["slot"], r["clock"], r["rep"], r["idx"]) == (s, c, i, j),
            "missing or shuffled request",
        )
        require(r["first"] == (i + j + s) % 2, "crossover")


def semantic(pair):
    ignored = set(run.TAGS) | {"wall_ms", "request_wall_ms", "prefetch0_ms"}
    a, b = ({k: v for k, v in x["reply"].items() if k not in ignored} for x in pair)
    require(a == b and a["sims_total"] == 160, "virtual behavior")


def wall(rows):
    z = [r["pair"][1]["reply"] for r in rows]
    bounds = [outside_search(q) for q in z]
    engine = [q["jan_engine_ns"] for q in z]
    rest = [b - e for (_, b), e in zip(bounds, engine, strict=True)]
    require(
        all(b >= u["jan_engine_eval_ns"] for (_, b), u in zip(bounds, z, strict=True)),
        "destruction exceeds residual",
    )
    late = [i for i, q in enumerate(z) if q["request_wall_ms"] > 8]
    return dict(
        residual_upper_ns=base.stats([b for _, b in bounds]),
        other_upper_ns=base.stats(rest),
        engine_share_lower=sum(engine) / sum(b for _, b in bounds),
        engine_above_reserve=sum(e > 1_250_000 for e in engine),
        residual_above_reserve=sum(a > 1_250_000 for a, _ in bounds),
        late_server_timestamp=len(late),
        late_engine_above_reserve=sum(engine[i] > 1_250_000 for i in late),
        late_without_engine_arithmetic=sum(
            round(z[i]["request_wall_ms"] * 1e6) - engine[i] > 8_000_000 for i in late
        ),
    )


def report(rows, clock):
    tags = [run.tags(r["pair"]) for r in rows]
    z = dict(
        comparison=base.summarize(rows, clock),
        engine_ns=base.stats([a for a, b in tags]),
        eval_increment_ns=base.stats([b - a for a, b in tags]),
    )
    if clock == "wall":
        z.update(wall(rows))
    return z


def audit(folder):
    path = folder / "paired.jsonl"
    binding = json.loads((folder / "binding.json").read_text())
    files = Path(run.__file__)
    require(
        binding["raw"] == digest(path)
        and binding["source"] == digest(files)
        and binding["patch"] == digest(files.with_suffix(".patch"))
        and binding["driver"] == digest(Path(base.__file__))
        and binding["input"] == base.SOURCE
        and all(binding[k] == v for k, v in DEV.items()),
        "manifest",
    )
    require(
        binding["binaries"][0] == run.PRIOR and len(set(binding["binaries"])) == 2,
        "binary",
    )
    inputs = base.fixtures()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    sequence(rows, len(inputs))
    for r in rows:
        req = r["req"]
        require(req == base.request(inputs[r["idx"]], r["clock"]), "request identity")
        run.tags(r["pair"])
        for x in r["pair"]:
            q = x["reply"]
            verify(req, q, None, None)
            require(
                q["evaluator_kind"] == "none_seeded_rollout"
                and x["rtt_ns"] >= round(q["request_wall_ms"] * 1e6),
                "CPU timing",
            )
            if r["clock"] == "wall":
                require(
                    q["budget_reserve_us"] == 1250
                    and q["request_deadline_miss"] == (q["request_wall_ms"] > 8),
                    "deadline",
                )
        if r["clock"] == "virtual":
            semantic(r["pair"])
    result = dict(
        **binding,
        folder=folder.name,
        binding=digest(folder / "binding.json"),
        audit=digest(Path(__file__)),
        requests=2 * len(rows),
    )
    for clock in ("virtual", "wall"):
        xs = [r for r in rows if r["clock"] == clock]
        result[clock] = {
            k: report(
                [
                    r
                    for r in xs
                    if k
                    in (
                        "all",
                        r["req"]["controller_mode"],
                        r["req"]["game"],
                        "slot" + str(r["slot"]),
                    )
                ],
                clock,
            )
            for k in ("all", A, B, "slot0", "slot1", *GAMES)
        }
    return result


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True, indent=2))
