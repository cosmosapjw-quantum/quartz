from checkpoint138 import *
import os, concurrent.futures as cf, time

P = read(D / "PLAN138.json")
E = read(D / "ENGINES138.json")
BIN = RUN / "mcts_demo138"
assert BIN.is_file()
env = os.environ.copy()
for k in list(env):
    if k.startswith(("QUARTZ_ORIGIN", "QUARTZ_MEMORY", "QUARTZ_NO_BUY")):
        env.pop(k)
for k, v in E["external"].items():
    assert sha(v["path"]) == v["sha256"]
env["QUARTZ_RAPFI_EVAL_EXE"] = E["external"]["pbrain-rapfi"]["path"]
env["QUARTZ_RAPFI_EVAL_WEIGHT"] = E["external"]["mix9svqfreestyle_bsmix.bin.lz4"][
    "path"
]
env["OMP_NUM_THREADS"] = "1"
env["OPENBLAS_NUM_THREADS"] = "1"


def run(lane, split, arm):
    raw = RUN / f"{split}_{lane}.jsonl"
    log = RUN / f"{split}_{lane}.stderr.log"
    assert not raw.exists(), str(raw)
    cmd = [str(BIN), "--hetero138", lane, split, arm]
    start = __import__("time").monotonic()
    with raw.open("w") as f, log.open("w") as e:
        try:
            r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=e, timeout=180)
            code = r.returncode
            status = "PASS" if code == 0 else "FAIL"
        except subprocess.TimeoutExpired:
            code = None
            status = "TIMEOUT"
    rows = []
    try:
        rows = [json.loads(l) for l in raw.open() if l.strip()]
    except ValueError:
        status = "INVALID_OUTPUT"
    roots = sum(z.get("type") == "root" for z in rows)
    games = sum(z.get("type") == "game" for z in rows)
    fs = {z.get("family") for z in rows}
    exp = 2 if split == "arena" else len(P[split + "_seeds"])
    if status == "PASS" and (
        len(fs) != exp or (games != 4 if split == "arena" else roots < exp)
    ):
        status = "INCOMPLETE"
    result = dict(
        lane=lane,
        split=split,
        status=status,
        exit=code,
        seconds=__import__("time").monotonic() - start,
        rows=len(rows),
        roots=roots,
        games=games,
        families=len(fs),
        raw_sha=sha(raw),
        stderr_sha=sha(log),
        argv=cmd,
    )
    print(
        "LANE138",
        lane,
        split,
        status,
        roots,
        games,
        round(result["seconds"], 2),
        flush=True,
    )
    return result


if __name__ == "__main__":
    split = sys.argv[1]
    arm = sys.argv[2] if len(sys.argv) > 2 else "T"
    lanes = P["lanes"]
    if len(sys.argv) > 3:
        lanes = sys.argv[3:]
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        fs = [pool.submit(run, l, split, arm) for l in lanes]
        out = [f.result() for f in cf.as_completed(fs)]
    write(
        D / f"RUN_{split.upper()}138.json",
        dict(
            results=sorted(out, key=lambda x: x["lane"]),
            binary_sha=sha(BIN),
            scope="bounded native per-lane execution; missing/failed lane excluded, not imputed; wall timings concurrent across lanes",
        ),
    )
