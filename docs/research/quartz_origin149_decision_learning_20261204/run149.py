from checkpoint149 import *
import os, time, concurrent.futures as cf

P = read(D / "PLAN149.json")
E = read(D / "ENGINES149.json")
BIN = RUN / "mcts_demo149"
prev = ROOT / "docs/research/quartz_origin140_risk_learning_20261203"
prev_run = ROOT.parent / "quartz_origin140_risk_learning_run_20261203"
prior = read(prev / "FREEZE140.json")
env = os.environ.copy()
for k in list(env):
    if k.startswith(
        (
            "QUARTZ_ORIGIN",
            "QUARTZ_MEMORY",
            "QUARTZ_NO_BUY",
            "QUARTZ140_STOP",
            "QUARTZ141_STOP",
            "QUARTZ142_STOP",
            "QUARTZ144_RISK",
            "QUARTZ145_RISK",
            "QUARTZ146_RISK",
            "QUARTZ147_ALLOC",
            "QUARTZ147_PROFILE_ARM",
            "QUARTZ148_ALLOC",
            "QUARTZ148_PROFILE_ARM",
            "QUARTZ149_ALLOC",
            "QUARTZ149_PROFILE_ARM",
        )
    ):
        env.pop(k)
for k, v in E["external"].items():
    assert sha(v["path"]) == v["sha256"], k
env["QUARTZ_RAPFI_EVAL_EXE"] = E["external"]["pbrain-rapfi"]["path"]
env["QUARTZ_RAPFI_EVAL_WEIGHT"] = E["external"]["mix9svqfreestyle_bsmix.bin.lz4"][
    "path"
]
env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def run(lane, split, opt=None):
    stem = f"{split}_{lane}" + (f"_{opt}" if opt is not None else "")
    raw = RUN / (stem + ".jsonl")
    log = RUN / (stem + ".stderr.log")
    assert not raw.exists(), raw
    cmd = [str(BIN), "--hetero149", lane, split]
    en = env.copy()
    small = split in ("cal_small", "test_small", "arena_small")
    if small:
        d = prev_run / "models" / lane / "1407"
        h = prior["model_hashes"][str((d / "B.bin").relative_to(prev_run))]
        assert sha(d / "B.bin") == h
        cmd.append(str(d))
    else:
        h = None
    if opt is not None:
        cmd.append(str(RUN / "models" / lane / str(opt)))
    if split == "test":
        en["QUARTZ149_ALLOC"] = read(D / "ALLOC149.json")["lanes"][lane]["config"]
    start = time.monotonic()
    with raw.open("w") as f, log.open("w") as e:
        try:
            proc = subprocess.run(
                cmd, cwd=ROOT, env=en, stdout=f, stderr=e, timeout=480
            )
            rc = proc.returncode
            status = "PASS" if rc == 0 else "FAIL"
        except subprocess.TimeoutExpired:
            rc = None
            status = "TIMEOUT"
    try:
        rows = [json.loads(l) for l in raw.open() if l.strip()]
    except ValueError:
        rows = []
        status = "INVALID_OUTPUT"
    n = len({r["family"] for r in rows})
    expected = (
        64
        if split == "train"
        else (12 if lane == "rapfi15" and split == "arena_native" else 2)
        if split.startswith("arena")
        else 24
    )
    if status == "PASS" and (
        n != expected
        or len(rows) != (2 * expected if split.startswith("arena") else expected)
    ):
        status = "INCOMPLETE"
    result = dict(
        lane=lane,
        split=split,
        opt=opt,
        status=status,
        exit=rc,
        seconds=time.monotonic() - start,
        rows=len(rows),
        families=n,
        raw=raw.name,
        raw_sha=sha(raw),
        stderr=log.name,
        stderr_sha=sha(log),
        argv=cmd,
        stop=None,
        old_model_sha=h,
    )
    print("LANE", stem, status, len(rows), round(result["seconds"], 2), flush=True)
    return result


def execute(split):
    assert BIN.is_file()
    if split in ("test", "neural", "arena", "arena_native"):
        frozen = read(D / "FREEZE149.json")
        assert frozen["binary_sha"] == sha(BIN)
        for name, h in frozen["model_hashes"].items():
            assert sha(RUN / name) == h
        for n, h in frozen["sources"].items():
            assert sha(D / (n + ".json")) == h
    opts = P["optimizer_seeds"] if split in ("neural", "arena") else [None]
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        fs = [ex.submit(run, l, split, o) for l in P["lanes"] for o in opts]
        rows = [f.result() for f in cf.as_completed(fs)]
    out = dict(
        binary_sha=sha(BIN),
        results=sorted(rows, key=lambda x: (x["lane"], x["opt"] or 0)),
        scope="failed lanes explicit, no imputation",
    )
    write(D / f"RUN_{split.upper()}149.json", out)
    assert all(z["status"] == "PASS" for z in rows), [
        (z["lane"], z["status"]) for z in rows if z["status"] != "PASS"
    ]
    return out


if __name__ == "__main__":
    execute(sys.argv[1])
