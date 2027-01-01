"""Apply a frozen rule to subsequently timed development requests, without choosing a margin."""

import json
from pathlib import Path
import tempfile
from . import dev_replay as d
from .dev_boundary import score_panel, run


def main():
    home = d.OUT / "p01/boundary"
    d.require(
        home.resolve() == home and d.digest(d.BIN) == d.BINARY, "unexpected source"
    )
    prior = home / "boundary.json"
    pre = json.loads(prior.read_text())
    d.require(pre == run(), "calibration mismatch")
    q, parent = pre["boundary_ns"], pre["parent_ns"]
    out = Path(tempfile.mkdtemp(dir=home))
    report = dict(
        **d.DEV,
        precommitted=d.digest(prior),
        source=d.digest(Path(__file__)),
        q_ns=q,
        parent_ns=parent,
        status="INCOMPLETE",
        binary=d.BINARY,
    )
    raw = out / "pairs.jsonl"
    print(out, flush=True)
    try:
        (out / "before.json").write_text(d.encode(report))
        inv = d.load_assets()
        rows = []
        with d.lease(), raw.open("x") as f:
            from .worker_v13 import load_checkpoint_file

            model = "Gen2-174"
            net = load_checkpoint_file(d.ASSETS / "models" / d.MODELS[model])
            for li, lane in enumerate(d.GAMES):
                rows.extend(d.play(out, f, model, 1, lane, li, d.BIN, net, inv))
            del net
        report.update(
            histories=d.audit_positions(rows),
            raw=d.digest(raw),
            blocks=d.fingerprint(
                {p.name: d.digest(p) for p in sorted(out.glob("*.blocks"))}
            ),
        )
        virtual = [r for r in rows if r["clock"] == "virtual"]
        report["virtual"] = v = d.summarize(virtual)
        report["wall"] = d.summarize([r for r in rows if r["clock"] == "wall"])
        d.require(
            len(rows) == 288 and v["repeat_mismatches"] == v["off_quota"] == 0,
            "incomplete",
        )
        traces = [r["costs"] for r in virtual if "costs" in r]
        d.require(len(traces) == 36, "missing traces")
        report["scores"] = score_panel(traces, q, parent)
        report["status"] = "SHADOW_ONLY"
        print(report["scores"])
    finally:
        (out / "retimed.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
