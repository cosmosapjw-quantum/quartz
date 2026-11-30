"""Bounded API verifier validation: eight reused-state root requests, no games."""
from paths100 import *
from copy import deepcopy
import argparse, collections, gzip, subprocess
import verify100 as scalar_core
import verify_api100 as api
import live95 as old

RAP = RUN / "mcts_native100"
RAW = RUN / "API_VERIFIER100.jsonl.gz"
REPORT = D / "API_VERIFIER100.json"
CORE_SHA = "c6a09099136a546672f2a10e14b17d9331a5d4196fe42bb8f9bcf802f9c3b188"
OLD_RUN = ROOT.parent / "quartz_origin99_resident_run_20261130"
PROTECTED = [
    D / "verify100.py", D / "arena100.py", D / "nn100.py",
    D / "ARENA_FREEZE100.json", D / "ARENA_LOCK100.json",
    D / "MULTIFREEZE100.json", D / "MULTILOCK100.json",
    ROOT / "src/mcts/four_axis.rs", ROOT / "src/mcts_server/rapfi_k36.rs",
    ROOT / "src/bin/quartz_multigame_decomp.rs",
    RAP, RUN / "quartz_multigame_resident100",
]


def protected():
    return {str(p): sha(p) for p in PROTECTED if p.exists()}


def read_rows(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def requests():
    found = {}
    for name in ("RAPDEV99_0.jsonl.gz", "RAPDEV99_1.jsonl.gz"):
        for row in read_rows(OLD_RUN / name):
            z = row["arms"]["3"]["receipt"].get("resident99")
            if z is not None and not z.get("inactive") and z["cell"] not in found:
                q = deepcopy(row["arms"]["1"]["request"])
                q.pop("target99")
                found[z["cell"]] = q
    assert set(found) == {0, 1, 2, 3}
    out = []
    for cell in range(4):
        q = deepcopy(found[cell])
        q["resident100"] = dict(delta=.5, guard=True, audit=bool(cell % 2),
                                mask=1 << cell, cell_deltas=[0, .25, .75, 1])
        out.append((f"cell_{cell}", q))
    for cell, mask in ((0, 0), (1, 13)):
        q = deepcopy(found[cell])
        q["resident100"] = dict(delta=.5, guard=False, audit=True,
                                mask=mask, cell_deltas=[0, .25, .75, 1])
        out.append((f"mask_off_{cell}", q))
    q = deepcopy(found[2])
    q["resident100"] = dict(delta=.375, guard=False)  # default audit/mask
    out.append(("scalar_defaults", q))
    q = deepcopy(found[0])
    q.update(history=[0, 15, 1, 16, 2, 17, 3, 18], seed=1)
    q["resident100"] = dict(delta=.5, guard=True, audit=True,
                            mask=0, cell_deltas=[0, .25, .75, 1])
    out.append(("cold_proof_bypass", q))
    assert len(out) == 8
    return out


class ApiServer(old.safe.Server):
    """Same native request transport, with stderr isolated from frozen arenas."""
    def __init__(self, folder):
        e = old.rf.e
        env = dict(os.environ, QUARTZ_RAPFI_EVAL_EXE=str(e.BRIDGE),
                   QUARTZ_RAPFI_EVAL_WEIGHT=str(e.W), RAYON_NUM_THREADS="4",
                   QUARTZ_DISABLE_QIPC_SHM="1")
        self.err = open(folder / "stderr.log", "a")
        self.p = subprocess.Popen(["nice", "-n", "5", str(RAP), "--server"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.err, env=env, start_new_session=True,
                                  bufsize=0)
        self.buf, self.clocks = b"", []
        try:
            a = self.request(dict(cmd="research_rapfi_shared_open"))
            assert a["status"] == "OPEN" and a["ready"] == "250615 mix9svq freestyle15"
            kids = Path(f"/proc/{self.p.pid}/task/{self.p.pid}/children").read_text().split()
            assert len(kids) == 1
            self.clocks = [e.clock(self.p.pid), e.clock(int(kids[0]))]
        except BaseException:
            self.abort()
            raise


def collect():
    assert not RAW.exists(), "Reuse saved raw with replay; never repeat root queries."
    assert sha(D / "verify100.py") == CORE_SHA
    before = protected()
    folder = RUN / "api_verifier100"
    folder.mkdir(exist_ok=False)
    cwd = Path.cwd()
    try:
        os.chdir(folder)
        with gzip.open(RAW, "wt", compresslevel=3) as f:
            def save(row):
                f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                f.flush()
            save(dict(kind="header", protected=before,
                      source=sha(Path(__file__)), sidecar=sha(D / "verify_api100.py"),
                      reused_inputs={str(p): sha(p) for p in
                                     (OLD_RUN / "RAPDEV99_0.jsonl.gz",
                                      OLD_RUN / "RAPDEV99_1.jsonl.gz")}))
            with ApiServer(folder) as s:
                for label, q in requests():
                    a = s.request(q)
                    save(dict(kind="query", label=label, request=q, response=a))
                    assert "error" not in a, (label, a)
            after = protected()
            save(dict(kind="footer", protected=after))
            assert before == after
    finally:
        os.chdir(cwd)


def evaluate():
    assert not REPORT.exists(), "Preserve existing verifier receipt."
    raw = read_rows(RAW)
    assert raw[0]["kind"] == "header" and raw[-1]["kind"] == "footer"
    assert raw[0]["protected"] == raw[-1]["protected"] == protected()
    assert sha(D / "verify100.py") == CORE_SHA
    cases = [row for row in raw if row["kind"] == "query"]
    assert len(cases) == 8
    counts = collections.Counter()
    cases_by_name = {}
    checks = []

    def accept(label, a, q):
        a0, q0 = deepcopy(a), deepcopy(q)
        api.verify_rap(a, q)
        assert a == a0 and q == q0
        counts["accepted"] += 1
        checks.append(dict(label=label, result="accepted", inputs_unchanged=True))

    def reject(label, a, q):
        a0, q0 = deepcopy(a), deepcopy(q)
        try:
            api.verify_rap(a, q)
        except AssertionError:
            assert a == a0 and q == q0
            counts["tamper_rejected"] += 1
            checks.append(dict(label=label, result="rejected", inputs_unchanged=True))
            return
        raise AssertionError(("tamper accepted", label))

    for row in cases:
        label, a, q = row["label"], row["response"], row["request"]
        accept(label, a, q)
        cases_by_name[label] = (a, q)
        if label.startswith("cell_"):
            assert a["resident100"]["delta"] != q["resident100"]["delta"]
            try:
                scalar_core.verify_rap(a, q)
            except AssertionError:
                counts["scalar_gap_reproduced"] += 1
                checks.append(dict(label=label, result="old_scalar_expected_rejection"))
            else:
                raise AssertionError("Original scalar gap not reproduced")
    assert counts["scalar_gap_reproduced"] == 4

    # Retest frozen scalar receipts without any engine calls. Original request
    # options are reconstructed from the stored scalar receipt/identity fields.
    parity = RUN / "NATIVE100_PARITY.jsonl.gz"
    for idx, row in enumerate(read_rows(parity)):
        if row["lane"] != "rapfi":
            continue
        a = row["result"]
        z = a["resident100"]
        q = dict(cmd="research_rapfi_k48", history=a["history"], seed=a["seed"],
                 cap=64, lock=True, trace=False, budget88=True, horizons=None,
                 resident100=dict(delta=z["delta"], guard=z["guard"],
                                  audit=z["audit"], mask=z["mask"]))
        accept(f"saved_scalar_{idx}", a, q)
        counts["saved_scalar_reused"] += 1

    a, q = cases_by_name["cell_0"]
    for key, value in (
        ("cell", 4), ("cell", 1), ("mask", 15), ("delta", .5),
        ("guard", False), ("audit", True), ("rival", None),
        ("inactive", True), ("played", a["resident100"]["rival"]),
    ):
        bad = deepcopy(a)
        bad["resident100"][key] = value
        reject(f"active_{key}_{value}", bad, q)
    bad = deepcopy(a)
    bad["resident100"]["values"][0] += .1
    reject("wrong_values", bad, q)
    bad = deepcopy(a)
    bad.pop("resident100")
    reject("missing_paid_receipt", bad, q)
    bad = deepcopy(a)
    bad["physical_nn"] += 1
    reject("wrong_physical_calls", bad, q)

    a, q = cases_by_name["mask_off_0"]
    for key, value in (("extra", 1), ("delta", .5),
                       ("mask", 15), ("played", a["resident100"]["rival"])):
        bad = deepcopy(a)
        bad["resident100"][key] = value
        reject(f"inactive_{key}", bad, q)
    bad_q, bad = deepcopy(q), deepcopy(a)
    bad_q["resident100"]["mask"] = bad["resident100"]["mask"] = 1
    reject("inactive_on_enabled_cell", bad, bad_q)
    bad = deepcopy(a)
    bad["resident100"]["rival"] = None
    reject("fabricated_no_rival", bad, q)

    a, q = cases_by_name["cell_1"]
    for key, value in (
        ("delta", float("nan")), ("delta", 2), ("delta", True),
        ("mask", 16), ("mask", True), ("guard", 1), ("audit", 1),
        ("cell_deltas", [0, 0, 0]), ("cell_deltas", [0, 0, 0, 2]),
        ("cell_deltas", [0, 0, 0, float("inf")]), ("unused", 1),
    ):
        bad_q = deepcopy(q)
        bad_q["resident100"][key] = value
        reject(f"invalid_request_{key}_{value}", a, bad_q)
    bad_q = deepcopy(q)
    bad_q["target99"] = [3, 15]
    reject("incompatible_old_target", a, bad_q)
    a, q = cases_by_name["cold_proof_bypass"]
    bad = deepcopy(a)
    bad["physical_nn"] = 1
    reject("proof_bypass_with_paid_call", bad, q)

    calls = sum(r["response"].get("physical_nn", r["response"]["NN_calls"]) for r in cases)
    out = dict(
        status="PASS", scope="API implementation validation only; no games or scientific strength credit",
        root_queries=8, physical_evaluator_calls=calls, counts=dict(counts), checks=checks,
        frozen_scalar_sha_before=raw[0]["protected"][str(D / "verify100.py")],
        frozen_scalar_sha_after=sha(D / "verify100.py"),
        protected_before=raw[0]["protected"], protected_after=protected(),
        raw=dict(file=str(RAW), sha256=sha(RAW)),
        reused_parity=dict(file=str(parity), sha256=sha(parity), reconstructed_scalar_requests=True),
        sidecar_sha256=sha(D / "verify_api100.py"), test_sha256=sha(Path(__file__)),
        covered_cells=[0, 1, 2, 3], full_engine_or_game_rerun=False,
    )
    write(REPORT, out)
    print(json.dumps({k: out[k] for k in (
        "status", "root_queries", "physical_evaluator_calls", "counts",
        "frozen_scalar_sha_before", "frozen_scalar_sha_after",
        "sidecar_sha256", "test_sha256")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["run", "replay"])
    args = parser.parse_args()
    if args.mode == "run":
        collect()
    evaluate()
