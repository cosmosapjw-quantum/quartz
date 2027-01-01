"""M02-only development ablation. Tier-12 NN row cap versus native replay.

Do not publish as an arena receipt. The hybrid protocol deliberately replaces excess
queries by a zero-value, uniform-legal evaluator. Wire model hashes identify the
loaded checkpoint only. An independent graph-slice counter measures GPU work.
"""

from collections import Counter
from contextlib import ExitStack
import hashlib
from pathlib import Path
import tempfile

import numpy as np

from . import dev_replay as dev

TARGET = dev.OUT / "p01/equal"
NATIVE = "native"
CAPPED = "nn_cap12_uniform_excess"
QUOTA = 12


def state_key(row):
    h = hashlib.sha256(
        dev.encode([row[k] for k in ("ply", "player", "n_actions", "legal")]).encode()
    )
    h.update(np.asarray(row["planes"], dtype="<f4").tobytes())
    return h.hexdigest()


class Meter:
    """Separate requested child states, realized network rows and graph slots."""

    def __init__(self, worker):
        self.worker = worker
        self.lane_id, self.n, self.ch = worker.lane_id, worker.n, worker.ch
        self.active = None
        dev.require(
            [t.B for t in worker.tiers] == [1, QUOTA, 48], "unexpected CUDA tiers"
        )
        for tier in worker.tiers:
            tier.run_slice = self._count_slice(tier.B, tier.run_slice)

    def detach(self):
        for tier in self.worker.tiers:
            del tier.run_slice

    def _count_slice(self, capacity, original):
        def measured(rows, vectorized):
            result = original(rows, vectorized)
            self.active["graphs"].append([len(rows), capacity])
            return result

        return measured

    def start(self, variant):
        dev.require(self.active is None and variant in (CAPPED, NATIVE), "meter state")
        self.active = dict(variant=variant, graphs=[], requests=[], uniform_rows=0)

    def run_rows(self, rows, vectorized=True):
        rec = self.active
        dev.require(rec is not None, "unsolicited GPU dispatch")
        rec["requests"].append(len(rows))
        if rows and "root" not in rec:
            rec["root"] = state_key(rows[0])
            rec["root_ply"] = rows[0]["ply"]
        if rec["variant"] == NATIVE:
            return self.worker.run_rows(rows, vectorized)
        out = np.zeros((len(rows), 1 + self.worker.L), dtype=np.float32)
        k = min(len(rows), QUOTA - sum(n for n, _ in rec["graphs"]))
        packing = gpu = 0
        if k:
            out[:k], packing, gpu = self.worker.run_rows(rows[:k], vectorized)
            rec.setdefault("nn_slices", []).append([state_key(row) for row in rows[:k]])
        for i, row in enumerate(rows[k:], k):
            width = len(row["legal"])
            dev.require(0 < width <= self.worker.L, "invalid legal count")
            out[i, 1 : width + 1] = 1.0 / width
        rec["uniform_rows"] += len(rows) - k
        return out, packing, gpu

    def finish(self, observed_batches):
        rec = self.active
        self.active = None
        dev.require(
            observed_batches == rec["requests"], "wire and worker dispatch mismatch"
        )
        rec["real_rows"] = sum(n for n, _ in rec["graphs"])
        rec["slots"] = sum(s for _, s in rec["graphs"])
        rec["offered"] = sum(observed_batches)
        dev.require(
            rec["real_rows"] + rec["uniform_rows"] == rec["offered"], "unaccounted rows"
        )
        return rec


def classify(group):
    dev.contrast(group)
    counters = [r["counter"] for r in group]
    flags = []
    variant = counters[0]["variant"]
    dev.require(
        variant in (CAPPED, NATIVE) and all(c["variant"] == variant for c in counters),
        "mixed",
    )
    if any(not c["real_rows"] for c in counters):
        flags.append("no_nn")
    if len({c.get("root") for c in counters}) != 1 or any(
        "root" not in c for c in counters
    ):
        flags.append("root_mismatch")
    if any(
        r["response"]["blocks"] != 10 or r["response"]["late_dropped"] or r["expired"]
        for r in group
    ):
        flags.append("incomplete")
    if any(
        dev.decision(group[k]) != dev.decision(group[3 - k])
        or counters[k] != counters[3 - k]
        for k in (0, 1)
    ):
        flags.append("unstable")
    if variant == CAPPED:
        if any(c["real_rows"] < QUOTA for c in counters):
            flags.append("under_quota")
        if any(c["real_rows"] > QUOTA for c in counters):
            flags.append("over_quota")
        if any(
            sum(map(len, c.get("nn_slices", []))) != c["real_rows"] for c in counters
        ):
            flags.append("wrong_graph")
    if len({c["real_rows"] for c in counters}) != 1:
        flags.append("unequal_rows")
    return flags


def summarize(rows):
    dev.require(len(rows) == len(dev.MODELS) * len(dev.GAMES) * 4 * 4, "partial run")
    groups = [rows[i : i + 4] for i in range(0, len(rows), 4)]
    dev.require(
        len({(g[0]["model"], g[0]["lane"], g[0]["j"]) for g in groups}) == len(groups),
        "duplicate group",
    )
    failures = [classify(g) for g in groups]
    valid = [g for g, f in zip(groups, failures) if not f]
    result = dict(
        groups=len(groups),
        valid_groups=len(valid),
        excluded=len(groups) - len(valid),
        exclusion_reasons=dict(Counter(k for fs in failures for k in fs)),
        same_slots_given_valid=sum(
            len({r["counter"]["slots"] for r in g}) == 1 for g in valid
        ),
        same_sims_given_valid=sum(
            len({r["response"]["sims_total"] for r in g}) == 1 for g in valid
        ),
        choice_differences_given_valid=sum(
            g[0]["response"]["chosen_idx"] != g[1]["response"]["chosen_idx"]
            for g in valid
        ),
        lanes={},
    )
    for arm in (dev.A, dev.B):
        c = [r["counter"] for r in rows if r["arm"] == arm]
        result[arm] = {
            k: sum(x[k] for x in c)
            for k in ("offered", "uniform_rows", "real_rows", "slots")
        }
        result[arm]["graph_calls"] = sum(len(x["graphs"]) for x in c)
        result[arm]["padding"] = result[arm]["slots"] - result[arm]["real_rows"]
        result[arm]["wire_batches"] = sum(len(x["requests"]) for x in c)
        result[arm]["under_quota_requests"] = sum(x["real_rows"] < QUOTA for x in c)
        result[arm]["over_quota_requests"] = sum(x["real_rows"] > QUOTA for x in c)
    result["by_actual_nn_rows"] = {}
    for label, equal in (("equal", True), ("different", False)):
        selected = [
            g
            for g in groups
            if (len({r["counter"]["real_rows"] for r in g}) == 1) == equal
        ]
        part = dict(groups=len(selected))
        for arm in (dev.A, dev.B):
            counters = [r["counter"] for g in selected for r in g if r["arm"] == arm]
            part[arm] = dict(
                real_rows=sum(x["real_rows"] for x in counters),
                graph_calls=sum(len(x["graphs"]) for x in counters),
                wire_batches=sum(len(x["requests"]) for x in counters),
                padding=sum(x["slots"] - x["real_rows"] for x in counters),
                uniform_rows=sum(x["uniform_rows"] for x in counters),
            )
        result["by_actual_nn_rows"][label] = part
    for lane in dev.GAMES:
        result["lanes"][lane] = sum(g[0]["lane"] == lane for g in valid)
    return result


def collect(raw, inventory):
    from .arena_adapter import PairedArenaSession
    from .worker_v13 import load_checkpoint_file

    records = {NATIVE: [], CAPPED: []}
    with raw.open("x") as fp:
        for m, (model, name) in enumerate(dev.MODELS.items()):
            ckpt = dev.ASSETS / "models" / name
            shared = load_checkpoint_file(ckpt)
            for li, (lane, family) in enumerate(dev.GAMES.items()):
                obs = f"obs_lofgo_no_{family}_plastic_ctm.bin"
                session = PairedArenaSession(
                    lane=lane,
                    rc_bin=dev.BIN,
                    ref_bin=dev.BIN,
                    ckpt_path=ckpt,
                    obs_path=dev.ASSETS / "observers" / obs,
                    ref_protocol="v13",
                    warmup_requests=0,
                    shared_model=shared,
                )
                with ExitStack() as lane_context:
                    servers = (session.rc_srv, session.ref_srv)
                    sockets = (session.rc_gs, session.ref_gs)
                    lane_context.callback(session.close)
                    for gs in sockets:
                        gs.worker = Meter(gs.worker)
                        lane_context.callback(gs.worker.detach)
                    opening_seed = 2026122000 + 100 * m + li
                    ops = servers[0].send(
                        dict(
                            cmd="sample_openings",
                            lane=lane,
                            n_pairs=4,
                            seed=opening_seed,
                        )
                    )["response"]["openings"]
                    dev.require(len(ops) == 4, "missing opening")
                    for j, op in enumerate(ops):
                        for variant in (
                            (NATIVE, CAPPED) if j % 2 == 0 else (CAPPED, NATIVE)
                        ):
                            for slot, arm in enumerate(dev.schedule(j)):
                                idx = slot % 2
                                srv, gs = servers[idx], sockets[idx]
                                reset = srv.send(
                                    dict(cmd="configure_prod", clear_cache=True)
                                )
                                dev.require(
                                    reset["response"]["configured"], "clear_cache"
                                )
                                req = dev.request(
                                    lane,
                                    op["moves"],
                                    arm,
                                    2026122050 + j,
                                    True,
                                    "virtual",
                                )
                                gs.worker.start(variant)
                                pos, skip = len(gs.batch_sizes), gs.expired_skips
                                mv = srv.send(req, timeout_ms=5000)
                                resp = mv["response"]
                                c = gs.worker.finish(gs.batch_sizes[pos:])
                                row = dict(
                                    **dev.DEV,
                                    model=model,
                                    lane=lane,
                                    clock="virtual",
                                    j=j,
                                    opening_seed=opening_seed,
                                    slot=slot,
                                    arm=arm,
                                    server=idx,
                                    counter=c,
                                    expired=gs.expired_skips - skip,
                                    request=req,
                                    response=resp,
                                    rtt_ns=mv["rtt_ns"],
                                )
                                fp.write(dev.encode(row) + "\n")
                                fp.flush()
                                dev.verify(
                                    req,
                                    resp,
                                    inventory["models"][name],
                                    inventory["observers"][obs],
                                )
                                records[variant].append(row)
                del gs, srv, servers, sockets, session
                print(model, lane, flush=True)
            del shared
    return records


def main():
    dev.require(
        TARGET.resolve() == TARGET and not TARGET.is_relative_to(dev.RUN),
        "unsafe output",
    )
    TARGET.mkdir(mode=0o700, parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=TARGET, prefix="run-"))
    print(out, flush=True)
    raw = out / "rows.jsonl"
    result = dict(
        **dev.DEV,
        status="INCOMPLETE",
        quota=QUOTA,
        binary_sha256=dev.BINARY,
        source_sha256=dev.digest(Path(__file__)),
        asset_inventory=dev.INVENTORY,
        worker_sha256=dev.WORKER,
        variant_note="First 12 NN states only. Excess rows uniform, value zero. Group must attain 12 on every arm.",
    )
    try:
        dev.require(dev.digest(dev.BIN) == dev.BINARY, "RC drift")
        with dev.lease():
            inventory = dev.load_assets()
            import torch

            dev.require(torch.cuda.is_available(), "CUDA required")
            result["gpu"] = torch.cuda.get_device_name()
            records = collect(raw, inventory)
        for key, rows in records.items():
            result[key] = summarize(rows)
        dev.require(
            all(
                a["counter"]["root"] == b["counter"]["root"]
                and a["request"] == b["request"]
                for a, b in zip(records[NATIVE], records[CAPPED], strict=True)
            ),
            "input mismatch",
        )
        result["histories"] = dev.audit_positions(records[NATIVE] + records[CAPPED])
        for variant in records:
            summary = result[variant]
            allowed = (
                {"unequal_rows", "under_quota"}
                if variant == CAPPED
                else {"unequal_rows"}
            )
            dev.require(
                not (set(summary["exclusion_reasons"]) - allowed),
                "invalid metering or repeat",
            )
        dev.require(result[CAPPED]["valid_groups"] > 0, "quota never attained")
        dev.require(dev.digest(dev.BIN) == dev.BINARY, "RC drift")
        result["status"] = "DIAGNOSTIC_ONLY"
    except BaseException as exc:
        result["failure"] = type(exc).__name__
        raise
    finally:
        if raw.exists():
            result["rows_sha256"] = dev.digest(raw)
        (out / "dev_summary.json").write_text(dev.encode(result) + "\n")
        print(dev.encode(result), flush=True)


if __name__ == "__main__":
    main()
