"""Origin173 diagnostic only. Run inside a complete checkout with sibling artifacts.
Uses the recorded GPU evaluation design. Does not train or persist new weights.
Point Q173_RUN and Q173_RUN171 at the original directories.
"""

import os
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(
        Path(os.environ.get("QUARTZ_DOCS_ROOT", Path(__file__).resolve().parents[2]))
        / "research"
        / "quartz_origin173_prod_release_20261214"
    ),
)
from multigen_all7_173 import (
    torch,
    np,
    random,
    ALL_LANES,
    RUN,
    load_rows_gz,
    exact_state_key,
    symmetry_orbit_key,
    batch,
    Reader,
    take,
    fam_avg,
    CKPT_COMBO171,
    HEADS,
    SEEDS,
)
from common173 import RUN171

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = True
tests = {}
total = removed = 0
for i, lane in enumerate(ALL_LANES):
    src = [
        load_rows_gz(RUN171 / f"rep171_0_{lane}_{m}.jsonl.gz")
        for m in ("fixed", "signed", "alloc")
    ]
    n = min(map(len, src))
    k = min(sum(a["finished"] for a in s) for s in src)
    rows = src[-1]
    random.Random(171).shuffle(rows)
    lab = [r for r in rows if r["finished"]][:k]
    used = {id(r) for r in lab}
    g0 = lab + [r for r in rows if id(r) not in used][: n - k]

    def keys(rs):
        return {exact_state_key(r) for r in rs}, {
            symmetry_orbit_key(lane, r) for r in rs
        }

    def keep(r, s):
        return (
            exact_state_key(r) not in s[0] and symmetry_orbit_key(lane, r) not in s[1]
        )

    def read(t):
        return sum(
            [load_rows_gz(RUN / f"gen{g}_{lane}_{t}.jsonl.gz") for g in [1, 2]], []
        )

    s12 = keys(read("train"))
    s0 = keys(g0)
    viable = [r for r in read("eval") if keep(r, s12)]
    rng = random.Random(17306 + i)
    test = []
    for e in (True, False):
        part = [r for r in viable if r["finished"] == e]
        rng.shuffle(part)
        test.extend(part)
    test = test[:600]
    mask = torch.tensor([keep(r, s0) for r in test], device="cuda")
    print(
        lane,
        len(test),
        int((~mask).sum()),
        sum(r["finished"] for r in test if keep(r, s0)),
    )
    total += len(test)
    removed += int((~mask).sum())
    tests[lane] = (batch(test), mask)
if (total, removed) != (3773, 7):
    raise ValueError((total, removed))


@torch.inference_mode()
def evaluate(path):
    ck = torch.load(path, map_location="cuda", weights_only=True)
    model = Reader(int(ck["cfg"]["moment"])).cuda()
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    result = [{}, {}]
    for lane, (b, mask) in tests.items():
        ys = []
        cs = []
        for i in range(0, len(mask), 256):
            sub = take(b, torch.arange(i, min(len(mask), i + 256), device="cuda"))
            logits, pred, *_ = model(sub)
            ys.append((pred - sub["z"]).square())
            cs.append(-(sub["pi"] * logits.log_softmax(1)).sum(1))
        for z, m in zip(result, (torch.ones_like(mask), mask)):
            j = b["end"] & m
            z[lane] = dict(
                mse=float(torch.cat(ys)[j].mean()) if j.any() else None,
                ce=float(torch.cat(cs)[m].mean()),
            )
    return [fam_avg(z, k) for z in result for k in ["mse", "ce"]]


print("original -> excluding Gen0")
print("Gen0", evaluate(CKPT_COMBO171))
for g in (1, 2):
    for _, h in HEADS:
        vals = [evaluate(RUN / f"fit173_gen{g}_s{s}_{h}.pt") for s in SEEDS]
        print(g, h, np.mean(vals, axis=0))
print("max reserved MiB", torch.cuda.max_memory_reserved() / 2**20)
