from checkpoint140 import *
import os, time, concurrent.futures as cf

P = read(D / "PLAN140.json")
E = read(D / "ENGINES140.json")
BIN = RUN / "mcts_demo140"
env = os.environ.copy()
for k in list(env):
    if k.startswith(
        ("QUARTZ_ORIGIN", "QUARTZ_MEMORY", "QUARTZ_NO_BUY", "QUARTZ140_STOP")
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
    cmd = [str(BIN), "--hetero140", lane, split]
    if opt is not None:
        cmd.append(str(RUN / "models" / lane / str(opt)))
    en = env.copy()
    if split in ("test", "arena_v"):
        g = read(D / "STOP140.json")["lanes"][lane]["choice"]
        if g is not None:
            en["QUARTZ140_STOP"] = f"{g['slot']}:{g['share']}"
    start = time.monotonic()
    with raw.open("w") as f, log.open("w") as e:
        try:
            proc = subprocess.run(
                cmd, cwd=ROOT, env=en, stdout=f, stderr=e, timeout=300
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
    expected = {
        "calibration": 24,
        "train": 64,
        "test": 24,
        "neural": 24,
        "arena": 2,
        "arena_v": 2,
    }[split]
    if status == "PASS" and (
        n != expected
        or (split.startswith("arena") and len(rows) != 4)
        or (not split.startswith("arena") and len(rows) != expected)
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
        stop=en.get("QUARTZ140_STOP"),
    )
    print("LANE", stem, status, len(rows), round(result["seconds"], 2), flush=True)
    return result


def execute(split):
    assert BIN.is_file()
    if split in ("test", "neural", "arena", "arena_v"):
        frozen = read(D / "FREEZE140.json")
        assert frozen["binary_sha"] == sha(BIN)
        for name, h in frozen["model_hashes"].items():
            assert sha(RUN / name) == h
        for n in ("SELECTION140", "STOP140", "TRAIN140", "EPS140"):
            assert frozen["sources"][n] == sha(D / (n + ".json"))
    opts = (
        P["optimizer_seeds"]
        if split in ("neural", "arena")
        else P["optimizer_seeds"][:1]
        if split == "arena_v"
        else [None]
    )
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        fs = [ex.submit(run, l, split, o) for l in P["lanes"] for o in opts]
        rows = [f.result() for f in cf.as_completed(fs)]
    out = dict(
        binary_sha=sha(BIN),
        results=sorted(rows, key=lambda x: (x["lane"], x["opt"] or 0)),
        scope="failed lanes explicit, no imputation",
    )
    write(D / f"RUN_{split.upper()}140.json", out)
    return out


if __name__ == "__main__":
    execute(sys.argv[1])
