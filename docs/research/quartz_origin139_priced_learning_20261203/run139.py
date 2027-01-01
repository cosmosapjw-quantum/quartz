from checkpoint139 import *
import os, time, concurrent.futures as cf

P = read(D / "PLAN139.json")
E = read(D / "ENGINES139.json")
BIN = RUN / "mcts_demo139"
env = os.environ.copy()
for k in list(env):
    if k.startswith(("QUARTZ_ORIGIN", "QUARTZ_MEMORY", "QUARTZ_NO_BUY")):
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
    cmd = [str(BIN), "--hetero139", lane, split]
    if opt is not None:
        cmd.append(str(RUN / "models" / lane / str(opt)))
    start = time.monotonic()
    with raw.open("w") as f, log.open("w") as e:
        try:
            proc = subprocess.run(
                cmd, cwd=ROOT, env=env, stdout=f, stderr=e, timeout=360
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
        "calibration": 6,
        "holdout": 8,
        "train": 32,
        "test": 12,
        "neural": 12,
        "arena": 2,
    }[split]
    if status == "PASS" and (n != expected or (split == "arena" and len(rows) != 4)):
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
    )
    print("LANE", stem, status, len(rows), round(result["seconds"], 2), flush=True)
    return result


def execute(split):
    assert BIN.is_file()
    if split in ("holdout", "test", "neural", "arena"):
        frozen = read(D / "FREEZE139.json")
        assert frozen["binary_sha"] == sha(BIN)
        for name, h in frozen["model_hashes"].items():
            assert sha(RUN / name) == h
        assert frozen["selection_sha"] == sha(D / "SELECTION139.json")
    opts = (
        P["optimizer_seeds"]
        if split == "neural"
        else P["optimizer_seeds"][:1]
        if split == "arena"
        else [None]
    )
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        fs = [ex.submit(run, l, split, o) for l in P["lanes"] for o in opts]
        rows = [f.result() for f in cf.as_completed(fs)]
    out = dict(
        binary_sha=sha(BIN),
        results=sorted(rows, key=lambda x: (x["lane"], x["opt"] or 0)),
        scope="partial or failed lanes explicitly excluded; no fabricated results",
    )
    write(D / f"RUN_{split.upper()}139.json", out)
    return out


if __name__ == "__main__":
    execute(sys.argv[1])
