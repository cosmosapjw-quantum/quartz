"""Post hoc recurrence audit of all six 8ms overruns. Never replaces the original rates."""

from pathlib import Path
import json
import tempfile
from contextlib import closing
from .deep_capture import BASE, OUT, d
from .dev_latency import stats


def main():
    from .arena_adapter import PairedArenaSession
    from .worker_v13 import load_checkpoint_file

    root = BASE / "guard"
    final = json.loads((OUT / "finalwall.json").read_text())
    infile = root / "tmppxmww_pi/joined.jsonl"
    paths = [d.BUILT, BASE / "p0fix/rc-guard"]
    d.require(
        d.digest(infile) == final["joined"]
        and [d.digest(p) for p in paths] == final["binaries"],
        "scope",
    )
    late = [
        z
        for z in map(json.loads, infile.read_text().splitlines())
        if z["rtt_ns"] > 8000000
    ]
    d.require(len(late) == 6, "missing overrun")
    out = Path(tempfile.mkdtemp(dir=root))
    print(out, flush=True)
    cases = []
    for mi, m in enumerate(d.MODELS):
        model = d.ASSETS / "models" / d.MODELS[m]
        shared = load_checkpoint_file(model)
        for i, row in enumerate(late):
            if row["model"] != m:
                continue
            lane = row["lane"]
            obs = (
                d.ASSETS
                / "observers"
                / ("obs_lofgo_no_" + d.GAMES[lane] + "_plastic_ctm.bin")
            )
            files = [out / f"{i}-{side}.blocks" for side in (0, 1)]
            env = [dict(QUARTZ_V12_BLOCK_LOG=str(p)) for p in files]
            logs = [[], []]
            with closing(
                PairedArenaSession(
                    lane=lane,
                    rc_bin=paths[0],
                    ref_bin=paths[1],
                    ref_protocol="v13",
                    rc_env=env[0],
                    ref_env=env[1],
                    ckpt_path=model,
                    obs_path=obs,
                    shared_model=shared,
                    warmup_requests=0,
                )
            ) as sess:
                for j in range(18):
                    for side in [0, 1] if j % 2 else [1, 0]:
                        srv = (sess.rc_srv, sess.ref_srv)[side]
                        sess._reset_game(srv)
                        req = row["request"]
                        r = srv.send(req, timeout_ms=6000)
                        z = r["response"]
                        d.verify(req, z, sess.ckpt_sha, sess.obs_sha)
                        logs[side].append(
                            dict(repeat=j - 2, rtt=r["rtt_ns"], response=z)
                        )
            for side, (log, file) in enumerate(zip(logs, files, strict=True)):
                for r, blocks in zip(
                    log, map(json.loads, file.read_text().splitlines()), strict=True
                ):
                    z = r["response"]
                    d.require(
                        len(blocks) == z["blocks"]
                        and sum(b["sims"] for b in blocks) == z["sims_total"],
                        "trace mismatch",
                    )
                    r.update(
                        first=z["prefetch0_ms"],
                        last=blocks[-1]["cost_ns"],
                        tactical=blocks[0].get("tactical"),
                    )
                dst = file.with_suffix(".json")
                dst.write_text(d.encode(log))
                q = log[2:]
                cases.append(
                    dict(
                        key=i,
                        version=side,
                        arm=row["arm"],
                        lane=lane,
                        model=m,
                        request=d.fingerprint(req),
                        log=d.digest(dst),
                        blocks=d.digest(file),
                        rtt=stats([r["rtt"] for r in q]),
                        over=sum(r["rtt"] > 8000000 for r in q),
                        last=stats([r["last"] for r in q]),
                        prefetch_ms=stats([r["first"] for r in q]),
                        search_over=sum(r["response"]["wall_ms"] > 8 for r in q),
                    )
                )
        del shared
    report = dict(
        **d.DEV,
        diagnostic=True,
        source=d.digest(Path(__file__)),
        base=d.digest(infile),
        cases=cases,
    )
    (out / "tail.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + chr(10)
    )
    print([(r["key"], r["version"], r["over"], r["search_over"]) for r in cases])


if __name__ == "__main__":
    main()
