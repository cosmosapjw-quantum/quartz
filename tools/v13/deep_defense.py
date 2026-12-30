"""Strict end-to-end regression on the 152 case panel and forbidden black defense."""

from contextlib import closing
import collections
from pathlib import Path
import sys
from .deep_cert import panel, transform, d


def exercise(binary, folder):
    folder.mkdir()
    batches = {}
    # Black cannot play 114 because it would create a vertical line of six.
    forbidden = [109, 110, 69, 111, 84, 112, 99, 113, 129, 0, 144, 2]
    for active in (False, True):
        opts = {"QUARTZ_DEV_CERTIFIED_DEFENSE": str(int(active))}
        counts = collections.Counter()
        rows = []
        with closing(d.PersistentServerV13(binary, env=opts)) as srv:
            cases = list(panel()) + [
                ("O", [transform(a, k) for a in forbidden], []) for k in range(8)
            ]
            for i, (rule, moves, safe) in enumerate(cases):
                req = d.request(
                    "gomoku15" if rule == "F" else "gomoku15_omok",
                    moves,
                    d.A,
                    173,
                    False,
                    "virtual",
                )
                req["virtual_clock_blocks"] = 2
                r = srv.send(req)["response"]
                z = r["chosen_idx"]
                proof = r.get("policy_source") == "certified_unique_defense"
                d.require(proof == (active and i < 128), "shortcut scope")
                if i < 128:
                    d.require([z] == safe, "missing defense")
                    if proof:
                        d.require(
                            r["root_value"] is None
                            and not r["value_available"]
                            and r["gpu_blocks"] == r["blocks"] == r["sims_total"] == 0
                            and r["visit_probs"] == [[z, 1.0]],
                            "value leakage",
                        )
                    else:
                        d.require(
                            r["root_value"] is not None
                            and r["blocks"] > 0
                            and r["sims_total"] > 0,
                            "lost legacy search",
                        )
                    counts["defense"] += 1
                    counts["missing_visit"] += int(
                        not proof and z not in dict(r["visit_probs"])
                    )
                elif 144 <= i < 152:
                    d.require([z] == safe and r["root_value"] == 1.0, "own win lost")
                    counts["counterwin"] += 1
                elif i >= 152:
                    d.require(z != transform(114, i - 152), "illegal defense")
                    counts["forbidden"] += 1
                else:
                    counts["quiet_or_double"] += 1
                rows.append(r)
        tag = "proof" if active else "legacy"
        path = folder / (tag + ".json")
        path.write_text(d.encode(rows) + "\n")
        batches[tag] = dict(counts=counts, raw=d.digest(path))
    results = dict(**d.DEV, binary=d.digest(binary), batches=batches)
    (folder / "results.json").write_text(d.encode(results) + "\n")
    print(results)


if __name__ == "__main__":
    exercise(*map(Path, sys.argv[1:]))
