#!/usr/bin/env python3
"""No-NN native initial-state overlap readback for the completed arena panel."""

from common151 import *
import numpy as np
from collections import defaultdict, Counter
from nn7_151 import save

BIN = RUN / "mcts_demo151"
OUT = RUN / "native"


def fkey(x):
    return hashlib.sha256(np.asarray(x, dtype="<f4").tobytes()).hexdigest()


def hkey(ids, debug):
    return tuple((int(i), str(d)) for i, d in zip(ids, debug))


def main():
    arena = read(OUT / "ARENA151.json")
    initials = {}
    sources = {}
    for result in arena["results"]:
        source = OUT / result["stdout"]
        assert sha(source) == result["stdout_sha"]
        for line in source.open():
            g = json.loads(line)
            n = g["initial_plies"]
            key = (g["lane"], g["family"])
            state = dict(ids=g["history"][:n], debug=g["history_debug"][:n])
            if key in initials:
                assert initials[key] == state
            else:
                initials[key] = state
                sources[str(key)] = dict(path=str(source), sha=sha(source))
    assert len(initials) == 46
    historical = {}
    input_hashes = {}
    for lane in sorted({key[0] for key in initials}):
        hh = defaultdict(list)
        ff = defaultdict(list)
        counts = Counter()
        for split in ("train", "calibration", "test"):
            path = ORUN / f"{split}_{lane}.jsonl"
            if not path.exists():
                continue
            input_hashes[str(path)] = sha(path)
            for line_no, line in enumerate(path.open(), 1):
                if not line.strip():
                    continue
                r = json.loads(line)
                ident = dict(split=split, line=line_no, family=r["family"], kind="root")
                hh[hkey(r["history"], r["history_debug"])].append(ident)
                ff[fkey(r["x"])].append(ident)
                counts[split + "_roots"] += 1
                for j, pair in enumerate(
                    r["teachers143"]["LE"]["expansion145"]["pairs"]
                ):
                    for arm in ("exact", "ordinary"):
                        z = pair[arm]
                        ident = dict(
                            split=split,
                            line=line_no,
                            family=r["family"],
                            kind=arm,
                            pair=j,
                        )
                        hh[
                            hkey(
                                r["history"] + z["suffix_ids"],
                                r["history_debug"] + z["suffix"],
                            )
                        ].append(ident)
                        ff[fkey(z["x"])].append(ident)
                        counts[split + "_aux"] += 1
        historical[lane] = (hh, ff, dict(counts))
    err = (OUT / "OPENING_READBACK.stderr").open("xb")
    proc = subprocess.Popen(
        [str(BIN), "--state151"],
        cwd=ROOT,
        env=env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=err,
        text=True,
        bufsize=1,
    )

    def request(req):
        proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
        proc.stdin.flush()
        response = json.loads(proc.stdout.readline())
        assert response["ok"], response
        return response

    results = []
    try:
        for (lane, family), state in sorted(initials.items()):
            initial = (
                {"chess960_index": 137}
                if lane == "chess960"
                else {"komi": 7.5}
                if lane.startswith("go") and not lane.startswith("gomoku")
                else {}
            )
            q = request(
                dict(
                    cmd="open",
                    lane=lane,
                    initial_options=initial,
                    include_features=True,
                    history=[
                        dict(policy_idx=i, display=d)
                        for i, d in zip(state["ids"], state["debug"])
                    ],
                )
            )
            hh, ff, counts = historical[lane]
            results.append(
                dict(
                    lane=lane,
                    family=family,
                    initial_history=state,
                    history_digest=q["history_digest"],
                    native_x_sha=fkey(q["x256"]),
                    historical_typed_history_matches=hh.get(
                        hkey(state["ids"], state["debug"]), []
                    ),
                    historical_encoded_input_matches=ff.get(fkey(q["x256"]), []),
                    historical_counts=counts,
                    native_terminal=q["terminal"],
                    native_metadata=q["metadata"],
                )
            )
            request(dict(cmd="close", session_id=q["session_id"]))
    finally:
        proc.terminate()
        proc.wait(timeout=3)
        err.close()
    result = dict(
        binary_sha=sha(BIN),
        source_sha=sha(__file__),
        native_panel_roots=46,
        results=results,
        typed_history_overlap_roots=sum(
            bool(z["historical_typed_history_matches"]) for z in results
        ),
        encoded_input_overlap_roots=sum(
            bool(z["historical_encoded_input_matches"]) for z in results
        ),
        input_hashes=input_hashes,
        arena_source_hashes=sources,
        scope="actual typed-history and float32 native encoded-input comparisons to historical root+aux states; encoded equality is observational alias, not full physical identity; encoded inequality does not prove no transposed physical state",
    )
    save(OUT / "OPENING_IDENTITY151.json", result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "native_panel_roots",
                    "typed_history_overlap_roots",
                    "encoded_input_overlap_roots",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
