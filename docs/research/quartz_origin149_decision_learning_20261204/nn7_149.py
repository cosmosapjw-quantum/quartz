from checkpoint149 import *
import os, traceback

os.environ.update(
    QUARTZ_NO_COMPILE="1",
    QUARTZ_DISABLE_NN_CACHE="1",
    QUARTZ_DISABLE_ASYNC_PIPELINE="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
sys.path.insert(0, str(ROOT / "scripts/p2"))
import p2bench as b
import torch

torch.set_num_threads(1)
b.RUST_BINARY = str(RUN / "mcts_demo149")
E = read(D / "ENGINES149.json")
# Use the same actual legacy evaluator path and model on both sides.
bank = b.opening_bank()
sel = [x for x in bank if x["split"] == "confirm"]
assert sel
opening = sel[149 % len(sel)]
out = {}
for key in ("NN7_41", "NN7_101", "NN7_211", "NN7_X1"):
    z = E["external"][key]
    assert sha(z["path"]) == z["sha256"]
    b.MODELS[key] = (z["path"], z["sha256"])
    try:
        rows = b.run_block(
            (key, "C3LI_t1@16", "A1_t1@16", [(opening, True), (opening, False)])
        )
        assert len(rows) == 2 and all(
            not q.get("illegal") and not q.get("server_restart")
            for r in rows
            for q in r["moves"]
        )
        # Physical row count is actual torch forward hook, no inference from logical counters.
        assert all(sum(r["agg"][a]["rows"] for a in ("X", "Y")) > 0 for r in rows)
        out[key] = dict(status="PASS", model_sha=z["sha256"], games=rows)
    except Exception as ex:
        out[key] = dict(
            status="BLOCKED",
            model_sha=z["sha256"],
            error=repr(ex),
            traceback=traceback.format_exc(),
        )
    print(
        "NN7",
        key,
        out[key]["status"],
        [(r["x_score"], r["agg"]) for r in out[key].get("games", [])],
        flush=True,
    )
write(
    D / "NN7_149.json",
    dict(
        opening=opening,
        results=out,
        scope="actual diagnostic same checkpoint C3LI vs A1 single-thread cap16, one reused-bank confirm opening pair each; not new P2 trial or TL training strength",
    ),
)
