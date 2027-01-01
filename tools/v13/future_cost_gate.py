"""Run a terminal-only certificate before paying for a real reader call."""

from pathlib import Path
import json
import subprocess
import sys
import time

from .dev_replay import require, digest


def choose(bounds):
    require(
        bounds
        and len({a for a, lo, h in bounds}) == len(bounds)
        and all(type(v) is int for line in bounds for v in line)
        and all(a >= 0 and -1 <= lo <= h <= 1 for a, lo, h in bounds),
        "interval",
    )
    return next(
        (a for a, lo, _ in bounds if all(a == b or lo >= u for b, _, u in bounds)), None
    )


def compile_gate(target, z):
    target.mkdir()
    source = Path(__file__).with_suffix(".rs")
    keys = json.loads(z.PANEL.with_name("origin.json").read_text())
    for tag, want in keys["rules"].items():
        f = tag.split("/")[-1].removeprefix("hetero139_") + ".rs"
        file = z.PANEL.with_name(f)
        require(digest(file) == want, "rule")
        (target / f).write_bytes(file.read_bytes())
    (target / source.name).write_bytes(source.read_bytes())
    libs = z.OUT / "build/release/build"
    (rng,) = libs.glob("rand/*/out/librand-*.rlib")
    require(digest(rng) == keys["rand"], "rand")
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "-O",
            source.name,
            "--extern",
            "rand=" + str(rng),
            *["-Ldependency=" + str(f) for f in sorted(libs.glob("*/*/out"))],
        ],
        cwd=target,
        check=True,
    )
    return target / source.stem


def main(dest):
    from . import online_verify as z, paid_leaf as p, paid_retest as r

    require(digest(z.PANEL) == z.PIN, "panel")
    binary = compile_gate(dest, z)

    def record(sess, pool, listener, lane, size, model, log, smoke):
        n = 0
        gs = sess.ref_gs
        count = len(gs.batch_sizes)
        with subprocess.Popen(
            [str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as proc:
            try:
                for x in p.inputs(size, lane):
                    i = x["i"]
                    x["seed"] = 5501000 + p.LANES.index(lane) * 1000 + i
                    row = dict(i=i, seed=x["seed"])
                    for gate in [False, True] if i % 2 else [True, False]:
                        start = time.perf_counter_ns()
                        before = len(gs.batch_sizes)
                        skip = None
                        if gate:
                            print(lane, *x["moves"], file=proc.stdin, flush=True)
                            side, nodes, ns, bounds = json.loads(proc.stdout.readline())
                            require([a for a, _, _ in bounds] == x["legal"], "legal")
                            skip = choose(bounds)
                            row.update(
                                side=side,
                                nodes=nodes,
                                ns=ns,
                                bounds=bounds,
                                skip=skip,
                                check_ns=time.perf_counter_ns() - start,
                            )
                        label = "gate" if gate else "base"
                        row[label] = (
                            None if skip is not None else r.measure(sess, lane, x, 10)
                        )
                        row[label + "_ns"] = time.perf_counter_ns() - start
                        require(
                            len(gs.batch_sizes) - before == int(skip is None), "charge"
                        )
                    if row["skip"] is None:
                        require(
                            all(
                                row["base"][k] == row["gate"][k]
                                for k in ("actual", "work", "keys")
                            ),
                            "replay",
                        )
                    else:
                        n += 1
                    p.t.log(log, row)
            finally:
                proc.stdin.close()
        require(
            proc.returncode == 0
            and i == 255
            and len(gs.batch_sizes) - count == 512 - n,
            "lifecycle",
        )
        return dict(n=i + 1, skipped=n)

    old = p.PANEL[8]
    try:
        p.PANEL[8] = z.PANEL
        p.run(dest / "gpu", 8, p.MODELS, record)
    finally:
        p.PANEL[8] = old
    manifest = json.loads((dest / "gpu/manifest.json").read_text())
    manifest.update(
        gate=digest(binary),
        gate_rs=digest(Path(__file__).with_suffix(".rs")),
        gate_py=digest(Path(__file__)),
        design=digest(dest.parent / "gate.txt"),
    )
    manifest["unused_probe"] = manifest.pop("binary")
    (dest / "gate.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
