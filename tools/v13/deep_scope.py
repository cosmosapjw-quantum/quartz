"""Compare opt-in scope at the CLI and across alternating typed server commands."""

from contextlib import closing
from pathlib import Path
import sys
import json
import os
import subprocess
import math
from .deep_cert import panel, d


def probe(binary, original=False):
    cases = list(panel())[:120:8]
    moves = ";".join(",".join(map(str, h)) for _, h, _ in cases)
    lane = "gomoku15_omok"
    results = {}
    for flag in ("0", "1"):
        env = {"QUARTZ_DEV_CERTIFIED_DEFENSE": flag}
        outputs = json.loads(
            subprocess.check_output(
                [
                    str(binary),
                    "--coevol166",
                    "parity_move",
                    lane,
                    d.A,
                    "173",
                    "8000",
                    "2",
                    "500000",
                    "0",
                    moves,
                ],
                env={**os.environ, **env},
                text=True,
            )
        )
        by = {"cli": outputs, "move": [], "search": []}
        with closing(d.PersistentServerV13(binary, env=env)) as srv:
            for _, h, _ in cases:
                for cmd in ("move", "search"):
                    req = d.request(lane, h, d.A, 173, False, "virtual")
                    req.update(cmd=cmd, virtual_clock_blocks=2)
                    by[cmd].append(srv.send(req)["response"])
        results[flag] = {}
        for cmd, rs in by.items():
            nulls = 0
            for (_, _, safe), r in zip(cases, rs, strict=True):
                d.require(
                    [r["move"] if cmd == "cli" else r["chosen_idx"]] == safe,
                    "wrong action",
                )
                missing = r["root_value"] is None
                d.require(
                    missing == (flag == "1" and (cmd == "move" or original)), "scope"
                )
                if missing:
                    d.require(
                        r["blocks"] == r["sims_total"] == 0
                        and r["visit_probs"] == [[safe[0], 1.0]],
                        "proof",
                    )
                    if cmd != "cli":
                        d.require(
                            r["value_available"] is False
                            and r["policy_source"] == "certified_unique_defense",
                            "missing provenance",
                        )
                else:
                    d.require(
                        math.isfinite(r["root_value"])
                        and r["sims_total"] > 0
                        and r["blocks"] > 0
                        and "policy_source" not in r,
                        "legacy",
                    )
                nulls += int(missing)
            results[flag][cmd] = dict(n=len(rs), no_value=nulls)
    return dict(binary=d.digest(binary), cases=results)


if __name__ == "__main__":
    print(d.encode(probe(Path(sys.argv[1]), sys.argv[2:] == ["--pre-fix"])))
