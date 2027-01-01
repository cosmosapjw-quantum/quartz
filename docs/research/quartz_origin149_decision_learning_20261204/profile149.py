from checkpoint149 import *
from run149 import env
import os, re, concurrent.futures as cf
from metrics149 import check

lanes = [
    "tictactoe",
    "gomoku7",
    "gravity_connect4",
    "hex5",
    "chess",
    "go9_cn",
    "rapfi15",
]


def profile(l, arm):
    d = RUN / "heaptrack" / l / arm
    d.mkdir(parents=True, exist_ok=False)
    raw = d / "raw.jsonl"
    log = d / "profiler.stderr"
    en = env.copy()
    en["QUARTZ149_PROFILE_ARM"] = arm
    argv = [
        "heaptrack",
        "--record-only",
        "-o",
        str(d / "heap"),
        str(RUN / "mcts_demo149"),
        "--hetero149",
        l,
        "profile",
    ]
    z = dict(
        lane=l,
        arm=arm,
        argv=argv,
        scope="main-process heaptrack instrumentation; no child heap or uninstrumented timing claim",
    )
    try:
        with raw.open("w") as f, log.open("w") as e:
            p = subprocess.run(argv, env=en, cwd=d, stdout=f, stderr=e, timeout=180)
        rr = [json.loads(x) for x in raw.open() if x.startswith("{")]
        assert p.returncode == 0 and len(rr) == 4
        for r in rr:
            check(r["receipt"])
            assert r["receipt"]["cap"] == 256 and r["receipt"]["arm"] == arm
        files = [f for f in d.glob("heap*") if f.is_file()]
        assert len(files) == 1, files
        out = d / "summary.txt"
        pr = subprocess.run(
            [
                "heaptrack_print",
                "-f",
                str(files[0]),
                "-p",
                "0",
                "-a",
                "0",
                "-T",
                "0",
                "-l",
                "0",
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        out.write_text(pr.stdout + "\n" + pr.stderr)
        assert pr.returncode == 0
        # Preserve literal reported units (heaptrack uses human-readable decimal).
        metrics = {}
        for k in (
            "calls to allocation functions",
            "temporary memory allocations",
            "peak heap memory consumption",
            "peak RSS",
            "total memory leaked",
        ):
            m = re.search(r"(?im)^" + re.escape(k) + r"[^:\n]*:\s*([^\n]+)", pr.stdout)
            if m:
                metrics[k] = m.group(1).strip()
        assert (
            "calls to allocation functions" in metrics
            and "peak heap memory consumption" in metrics
        ), pr.stdout[-1200:]
        z.update(
            status="PASS",
            metrics=metrics,
            rows=len(rr),
            files={str(f.relative_to(RUN)): sha(f) for f in (raw, log, out, files[0])},
        )
    except Exception as ex:
        z.update(
            status="BLOCKED",
            error=repr(ex)[:1600],
            files={str(f.relative_to(RUN)): sha(f) for f in d.iterdir() if f.is_file()},
        )
    print("HEAP", l, arm, z["status"], z.get("metrics", z.get("error")), flush=True)
    return z


def main():
    out = []
    # Two independent processes at once, no attach to production.
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        for v in ex.map(
            lambda x: profile(*x), [(l, a) for l in lanes for a in ("CA", "BV", "DV")]
        ):
            out.append(v)
    parity = []
    for l in lanes:
        a, b, c = [z for z in out if z["lane"] == l]
        if any(z["status"] != "PASS" for z in (a, b, c)):
            continue

        def get(z):
            p = RUN / "heaptrack" / l / z["arm"] / "raw.jsonl"
            return [json.loads(x) for x in p.open() if x.startswith("{")]

        x, y, z = get(a), get(b), get(c)
        ks = (
            "best_debug",
            "counts",
            "q_est",
            "evals",
            "visits",
            "facts",
            "bounds",
            "expansion145",
            "interior144",
            "encoded_bytes",
        )
        for u, v in zip(x, y):
            assert (
                u["family"] == v["family"]
                and u["history"] == v["history"]
                and all(u["receipt"][k] == v["receipt"][k] for k in ks)
            )
        for u, v in zip(x, z):
            assert (
                u["family"] == v["family"]
                and u["history"] == v["history"]
                and all(u["receipt"][k] == v["receipt"][k] for k in ks)
            )
        parity.append(dict(lane=l, roots=len(x), cap=256, arms=["CA", "BV", "DV"]))
    write(
        D / "PROFILE149.json",
        dict(
            results=out,
            parity=parity,
            heaptrack_version=subprocess.check_output(
                ["heaptrack", "--version"], text=True
            ).strip(),
            scope="actual fresh processes; peak live requested heap, total allocation calls, heaptrack overhead; no child memory. Separate from uninstrumented timing.",
        ),
    )


if __name__ == "__main__":
    main()
