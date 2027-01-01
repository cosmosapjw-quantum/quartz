from checkpoint123 import *
import experiment123 as ex, random, collections as C


def gen(split):
    p = read(D / "PLAN123.json")
    panel = p["panels"][split]
    m = p["model"]
    assert sha(panel["path"]) == panel["sha256"] and sha(m["path"]) == m["sha256"]
    env = os.environ.copy()
    env.update(
        P2_RUST_BINARY=str(ex.OLD),
        QUARTZ_NO_COMPILE="1",
        QUARTZ_DISABLE_NN_CACHE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    f = RUN / (split.upper() + "123.jsonl")
    assert not f.exists()
    cmd = [
        str(ex.PY),
        str(ROOT / "scripts/p2/p2bench.py"),
        "--x",
        ex.SPECS["T"],
        "--y",
        ex.SPECS["X"],
        "--models",
        "X1=" + m["path"],
        "--openings-file",
        panel["path"],
        "--workers",
        "2",
        "--block",
        "4",
        "--out",
        str(f),
    ]
    with f.with_suffix(".log").open("w") as o:
        r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=o, stderr=subprocess.STDOUT)
    assert r.returncode == 0, f.with_suffix(".log").read_text()[-2000:]


def extract():
    p = read(D / "PLAN123.json")
    out = {}
    seen = set()
    for split in ("behavdev", "behavtest"):
        f = RUN / (split.upper() + "123.jsonl")
        panel = p["panels"][split]
        games = [json.loads(l) for l in f.open()]
        manifest = read(f.with_suffix(".manifest.json"))
        assert (
            manifest["binary_sha256"] == sha(ex.OLD)
            and manifest["openings_file_sha256"] == panel["sha256"]
        )
        ids = {q["opening_id"]: q for q in read(panel["path"])["openings"]}
        assert len(games) == 2 * len(ids) and {
            (g["opening_id"], g["x_black"]) for g in games
        } == {(i, c) for i in ids for c in (True, False)}
        rng = random.Random(12371 if split == "behavdev" else 12372)
        selected = []
        counts = C.Counter()
        for oid, q in ids.items():
            g = next(g for g in games if g["opening_id"] == oid and g["x_black"])
            h = q["moves"].copy()
            eligible = []
            board = [0] * 49
            for i, m in enumerate(h):
                board[m] = 1 if i % 2 == 0 else -1
            win = 0
            for i, z in enumerate(g["moves"]):
                pl = 1 if i % 2 == 0 else -1
                assert z["side"] == ("X" if pl == 1 else "Y")
                ex.audit(z, "T" if pl == 1 else "X")
                assert not board[z["best"]] and not win
                if pl == 1 and ex.decision(z) is not None:
                    eligible.append((i, h.copy()))
                board[z["best"]] = pl
                h.append(z["best"])
                if ex.b.winner_after(board, z["best"], pl):
                    win = pl
                    assert i == len(g["moves"]) - 1
            assert win or all(board)
            assert g["x_score"] == (0.5 if not win else float(win == 1))
            rng.shuffle(eligible)
            # Retain original opening if the baseline never reaches an uncertain state.
            if not eligible:
                eligible = [(0, q["moves"])]
            item = next(((i, h) for i, h in eligible if ex.key(h) not in seen), None)
            assert item is not None, "reached-state duplicate"
            i, h = item
            seen.add(ex.key(h))
            z = g["moves"][i]
            counts["eligible"] += bool(ex.decision(z))
            counts["depth_" + str(len(h))] += 1
            selected.append(
                dict(
                    opening_id="O" + str(len(h)) + "_" + "_".join(f"{m:02}" for m in h),
                    moves=h,
                    depth=len(h),
                    family=oid,
                    fold="second"
                    if len(selected) < 24 and split == "behavdev"
                    else "first"
                    if split == "behavdev"
                    else "test",
                    source_index=i,
                    source_best=z["best"],
                    source_game_sha=hashlib.sha256(
                        json.dumps(g, sort_keys=True).encode()
                    ).hexdigest(),
                    sha=hashlib.sha256(json.dumps(ex.key(h)).encode()).hexdigest()[:16],
                )
            )
        dest = D / (
            "OPEN_CAUSAL" + ("DEV" if split == "behavdev" else "TEST") + "123.json"
        )
        write(
            dest,
            dict(
                openings=selected,
                source_sha=sha(f),
                scope="one actual black-to-move reached root per fresh T/X opening family; choose among decision receipts without reading outcomes; fallback original opening",
            ),
        )
        out["causaldev" if split == "behavdev" else "causaltest"] = dict(
            path=str(dest),
            sha256=sha(dest),
            n=len(selected),
            counts=dict(counts),
            source=str(f),
            source_sha=sha(f),
        )
    write(D / "REACH123.json", out)
    return out


if __name__ == "__main__":
    for s in ("behavdev", "behavtest"):
        gen(s)
    print(json.dumps(extract()), flush=True)
