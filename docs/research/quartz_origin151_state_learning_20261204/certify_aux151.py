#!/usr/bin/env python3
"""Revalidate all archived exact-selected native aux states through --state151.

Original labels/files remain immutable. Corrected labels are separate receipts.
Only known values with certified support and matching native input/legal identity
are consumed by both S5R and LC151.
"""

from common151 import *
import argparse, select, time, traceback
from collections import Counter
import numpy as np

OUT = RUN / "native"
CERT = OUT / "certification"
BIN = RUN / "mcts_demo151"
DEPTH = 3
NODE_CAP = 10000
FEATURE_ATOL = 1e-6


def save(p, z):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + ".partial")
    t.write_text(json.dumps(z, sort_keys=True, indent=2, allow_nan=False) + "\n")
    os.replace(t, p)


def aux_key(lane, family, pair):
    z = pair["exact"]
    return json.dumps(
        [lane, int(family), int(z["paid_ordinal"]), int(z["iteration"]), z["suffix"]],
        separators=(",", ":"),
    )


class Native:
    def __init__(self):
        CERT.mkdir(parents=True, exist_ok=True)
        self.err = (CERT / "server.stderr").open("ab")
        self.proc = subprocess.Popen(
            [str(BIN), "--state151"],
            cwd=ROOT,
            env=env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.err,
            text=True,
            bufsize=1,
        )

    def request(self, payload, timeout=60):
        self.proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self.proc.stdin.flush()
        ready, _, _ = select.select([self.proc.stdout], [], [], timeout)
        if not ready:
            raise TimeoutError("state151 certification request timeout")
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"state151 EOF {self.proc.poll()}")
        result = json.loads(line)
        if not result.get("ok"):
            raise RuntimeError(result)
        return result

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.err.close()


def original_rows():
    lanes = read(OD / "PLAN150.json")["lanes"]
    for lane in lanes:
        source = ORUN / f"train_{lane}.jsonl"
        source_sha = sha(source)
        with source.open() as f:
            for line_no, line in enumerate(f, 1):
                row = json.loads(line)
                for i, pair in enumerate(
                    row["teachers143"]["LE"]["expansion145"]["pairs"]
                ):
                    yield lane, source, source_sha, line_no, row, i, pair


def inspect_result(original, state, proof):
    x = np.asarray(original["x"], dtype=np.float32)
    actual = np.asarray(state["x256"], dtype=np.float32)
    if x.shape != actual.shape:
        raise ValueError("feature shape mismatch")
    error = float(np.max(np.abs(x - actual)))
    if not np.isfinite(error) or error > FEATURE_ATOL:
        raise ValueError(f"archived/native feature mismatch {error}")
    if int(state["current_player"]) != int(original["player"]):
        raise ValueError("aux player mismatch")
    old_keys = list(zip(original["legal"], original["legal_debug"]))
    new_keys = [(int(q["policy_idx"]), q["display"]) for q in state["legal"]]
    if len(set(old_keys)) != len(old_keys) or len(set(new_keys)) != len(new_keys):
        raise ValueError("ambiguous typed legal identity")
    if set(old_keys) != set(new_keys):
        raise ValueError("typed legal set mismatch")
    order = {k: i for i, k in enumerate(new_keys)}
    children = proof["child_exact"]
    support = proof["support"]
    value = proof["value_exact"]
    if len(children) != len(new_keys) or len(support) != len(new_keys):
        raise ValueError("certificate legal dimensions")
    common = dict(
        feature_max_abs_error=error,
        feature_byte_identical=x.tobytes() == actual.tobytes(),
        original_x_sha=hashlib.sha256(x.astype("<f4").tobytes()).hexdigest(),
        native_x_sha=hashlib.sha256(actual.astype("<f4").tobytes()).hexdigest(),
        legal_set_identical=True,
        legal_order_identical=old_keys == new_keys,
    )
    if value is None:
        return dict(common, status="UNKNOWN_CERTIFICATE", usable=False)
    if value not in (-1, 0, 1):
        raise ValueError("invalid certificate value")
    if any(v is not None and v not in (-1, 0, 1) for v in children):
        raise ValueError("invalid child exact value")
    if value < 1 and (any(v is None for v in children) or max(children) != value):
        raise ValueError("nonwinning exact value lacks complete child bounds")
    verified = [bool(s and children[i] == value) for i, s in enumerate(support)]
    if not any(verified):
        return dict(common, status="UNKNOWN_SUPPORT", usable=False)
    aligned = [verified[order[k]] for k in old_keys]
    if not any(aligned):
        raise ValueError("no aligned certified support")
    prior = np.asarray(original["empirical"], dtype=np.float64)
    mass = float(prior[np.asarray(aligned)].sum())
    policy = (
        [float(prior[i] / mass) if aligned[i] else 0.0 for i in range(len(prior))]
        if mass > 0
        else [float(s) / sum(aligned) for s in aligned]
    )
    changed = (
        value != original["value_exact"]
        or max(abs(a - b) for a, b in zip(policy, original["policy_exact"])) > 1e-6
    )
    return dict(
        common,
        status="CORRECTED" if changed else "REVALIDATED",
        usable=True,
        corrected_value=value,
        corrected_policy=policy,
        corrected_support=aligned,
        corrected_child_exact=[children[order[k]] for k in old_keys],
        historical_value=original["value_exact"],
        historical_policy=original["policy_exact"],
        target_changed=changed,
    )


def run():
    verify_static()
    if not BIN.exists():
        raise FileNotFoundError(BIN)
    identity = dict(
        binary=str(BIN),
        binary_sha=sha(BIN),
        script_sha=sha(__file__),
        depth=DEPTH,
        node_cap=NODE_CAP,
        feature_atol=FEATURE_ATOL,
        original_sources={
            lane: sha(ORUN / f"train_{lane}.jsonl")
            for lane in read(OD / "PLAN150.json")["lanes"]
        },
    )
    OUT.mkdir(parents=True, exist_ok=True)
    CERT.mkdir(parents=True, exist_ok=True)
    ip = CERT / "IDENTITY.json"
    if ip.exists():
        old = read(ip)
        # A corrected binary/script requires a new explicit revalidation directory.
        assert old == identity, "certification execution identity changed"
    else:
        save(ip, identity)
    server = Native()
    results = []
    lookup = {}
    try:
        for lane, source, source_sha, line_no, row, index, pair in original_rows():
            z = pair["exact"]
            key = aux_key(lane, row["family"], pair)
            path = CERT / lane / f"{row['family']}_{index}.json"
            if path.exists():
                receipt = read(path)
                assert receipt["identity"] == identity and receipt["key"] == key
            else:
                ids = row["history"] + z["suffix_ids"]
                displays = row["history_debug"] + z["suffix"]
                assert len(ids) == len(displays)
                initial = (
                    {"chess960_index": 137}
                    if lane == "chess960"
                    else {"komi": 7.5}
                    if lane.startswith("go") and not lane.startswith("gomoku")
                    else {}
                )
                req = dict(
                    cmd="open",
                    lane=lane,
                    initial_options=initial,
                    history=[
                        dict(policy_idx=int(a), display=d)
                        for a, d in zip(ids, displays)
                    ],
                    include_features=True,
                )
                receipt = dict(
                    key=key,
                    identity=identity,
                    lane=lane,
                    family=row["family"],
                    pair_index=index,
                    original_source=str(source),
                    original_sha=source_sha,
                    line=line_no,
                    request=req,
                    original_value=z["value_exact"],
                    original_policy=z["policy_exact"],
                    original_support=z["support"],
                    raw_policy_empirical=z["empirical"],
                    raw_value_empirical=z["value_empirical"],
                    status="RUNNING",
                    usable=False,
                )
                sid = None
                started = time.perf_counter()
                cpu = time.process_time()
                try:
                    opened = server.request(req)
                    sid = opened["session_id"]
                    receipt["open"] = opened
                    answer = server.request(
                        dict(
                            cmd="certify",
                            session_id=sid,
                            state_version=opened["state_version"],
                            max_depth=DEPTH,
                            node_cap=NODE_CAP,
                            include_features=True,
                        )
                    )
                    receipt["certify"] = answer
                    if answer["history_digest"] != opened["history_digest"]:
                        raise ValueError("certificate changed state history")
                    receipt.update(inspect_result(z, answer, answer["proof"]))
                except Exception as exc:
                    receipt.update(
                        status="REVALIDATION_ERROR",
                        error=repr(exc),
                        traceback=traceback.format_exc(),
                        usable=False,
                    )
                finally:
                    if sid is not None:
                        try:
                            server.request(dict(cmd="close", session_id=sid))
                        except Exception as exc:
                            receipt["close_error"] = repr(exc)
                    receipt["wall_seconds"] = time.perf_counter() - started
                    receipt["python_cpu_seconds"] = time.process_time() - cpu
                save(path, receipt)
            results.append(
                dict(
                    key=key,
                    lane=lane,
                    family=row["family"],
                    pair_index=index,
                    status=receipt["status"],
                    usable=receipt["usable"],
                    receipt=str(path),
                    receipt_sha=sha(path),
                )
            )
            lookup[key] = dict(
                status=receipt["status"],
                usable=receipt["usable"],
                receipt=str(path),
                receipt_sha=sha(path),
                **{
                    k: receipt[k]
                    for k in (
                        "corrected_value",
                        "corrected_policy",
                        "corrected_support",
                        "target_changed",
                    )
                    if k in receipt
                },
            )
            if len(results) % 25 == 0:
                print(
                    "CERT151",
                    len(results),
                    dict(Counter(r["status"] for r in results)),
                    flush=True,
                )
    finally:
        server.close()
    assert len(results) == 475
    summary = dict(
        identity=identity,
        results=results,
        lookup=lookup,
        total=475,
        counts=dict(Counter(r["status"] for r in results)),
        lanes={
            lane: dict(Counter(r["status"] for r in results if r["lane"] == lane))
            for lane in read(OD / "PLAN150.json")["lanes"]
        },
        policy="S5R and LC151 consume identical usable corrected rows; unknown/errors excluded. Historical raw labels immutable.",
        original_labels_semantics="previously named exact, now revalidated under corrected native winning perspective",
    )
    save(OUT / "CERTIFICATES.json", summary)
    print("CERT151_COMPLETE", json.dumps(summary["counts"]), flush=True)
    verify_static()
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    if not a.run:
        ap.error("--run required")
    run()


if __name__ == "__main__":
    main()
