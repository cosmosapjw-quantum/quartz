from checkpoint150 import *
import os, time, concurrent.futures as cf

P = read(D / "PLAN150.json")
E = read(D / "ENGINES150.json")
BIN = RUN / "mcts_demo150"
env = os.environ.copy()
for k in list(env):
    if k.startswith(
        ("QUARTZ_ORIGIN", "QUARTZ_MEMORY", "QUARTZ_NO_BUY", "QUARTZ14", "QUARTZ150_")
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
    cmd = [str(BIN), "--hetero150", lane, split]
    en = env.copy()
    if opt is not None:
        cmd.append(str(RUN / "models" / lane / str(opt)))
    if split == "probe_route":
        en["QUARTZ150_ROUTER"] = read(D / "ROUTE150.json")["lanes"][lane]["config"]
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
    expected = (
        48
        if split == "train"
        else 2
        if split.startswith("arena")
        else 96
        if split in ("probe_cal", "probe_test", "probe_route")
        else 48
        if split == "probe_accept"
        else 16
    )
    if status == "PASS" and (
        n != expected
        or len(rows) != (2 * expected if split.startswith("arena") else expected)
    ):
        status = "INCOMPLETE"
    z = dict(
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
    print("LANE", stem, status, len(rows), round(z["seconds"], 2), flush=True)
    return z


def execute(split):
    assert BIN.is_file()
    if split in ("test", "neural", "arena", "arena_native"):
        f = read(D / "FREEZE150.json")
        assert f["binary_sha"] == sha(BIN)
        for p, h in f["model_hashes"].items():
            assert sha(RUN / p) == h
        for p, h in f["sources"].items():
            assert sha(D / p) == h
    lanes = (
        ["tictactoe", "hex5", "gravity_connect4"]
        if split.startswith("probe_")
        else P["lanes"]
    )
    opts = P["optimizer_seeds"] if split in ("neural", "arena") else [None]
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        fs = [ex.submit(run, l, split, o) for l in lanes for o in opts]
        rows = [f.result() for f in cf.as_completed(fs)]
    out = dict(
        binary_sha=sha(BIN),
        results=sorted(rows, key=lambda z: (z["lane"], z["opt"] or 0)),
        scope="actual native executions, explicit failure no imputation",
    )
    write(D / f"RUN_{split.upper()}150.json", out)
    assert all(z["status"] == "PASS" for z in rows), [
        (z["lane"], z["status"]) for z in rows if z["status"] != "PASS"
    ]
    return out


if __name__ == "__main__":
    execute(sys.argv[1])
