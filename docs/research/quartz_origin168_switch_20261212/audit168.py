"""Mechanical checks on Rust execution and evidence boundaries."""

from generate168 import D, RUN, FAMILY, digest
import gzip, json, re


def main():
    report = {}

    def compare(file):
        out = [json.loads(l) for l in (RUN / file).read_text().splitlines()]
        for row in out:
            for s in row["steps"]:
                s.pop("cost_us")
                s.pop("terminal_gain", None)
        return out

    a, b = [compare(k) for k in ("ref.jsonl", "after.jsonl")]

    def path(items):
        return [
            (r["root_id"], s["t"], s["q_id"], s["a0"], s["a_q"])
            for r in items
            for s in r["steps"]
        ]

    assert len(a) == len(b) == 4
    report["base_path_equal"] = path(a) == path(b)
    report["base_nonclock_equal"] = a == b
    report["base_probe_sha"] = [
        digest(RUN / file) for file in ("ref.jsonl", "after.jsonl")
    ]
    tests = (RUN / "tests.log").read_text()
    assert (
        "test mcts::controller166::signed_switch_preserves_losses_and_abstains ... ok"
        in tests
    )
    report["rust"] = re.findall("test result: .*", tests)
    assert report["rust"] and all("0 failed" in r for r in report["rust"])
    report["cf"] = {}
    for lane in FAMILY:
        with gzip.open(RUN / f"{lane}_cf.jsonl.gz") as f:
            a = [s for r in f for s in json.loads(r)["steps"]]
        assert all(
            s["flipped"] == (s["a0"] != s["a_q"])
            and abs(s["realized_gain"]) <= 2 * s["flipped"]
            and (s["terminal_gain"] is None or s["terminal_gain"] == s["realized_gain"])
            for s in a
        )
        report["cf"][lane] = dict(
            steps=len(a),
            switches=sum(s["flipped"] for s in a),
            censored=sum(s["terminal_gain"] is None for s in a),
            positive=sum(s["realized_gain"] > 0 for s in a),
            negative=sum(s["realized_gain"] < 0 for s in a),
        )
    cells = json.loads((D / "external.json").read_text())["cells"]
    report["external"] = dict(
        engines=sorted(set(x["engine"] for x in cells)),
        cells=len(cells),
        records=sum(len(x["rows"]) for x in cells),
        legal=sum(r.get("legal") is True for x in cells for r in x["rows"]),
    )
    print(report)
    (D / "tests.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
