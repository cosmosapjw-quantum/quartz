"""Development-only Tier-1 adapter for the cap12 ablation.

Run as a single process. The existing Meter, frozen binaries, native arm and
wire order stay intact. The cap12 arm submits one true state per graph replay.
"""

from contextlib import contextmanager
from pathlib import Path
import tempfile

import numpy as np

from . import dev_equal as eq
from . import dev_replay as dev


class SerialMeter(eq.Meter):
    def run_rows(self, rows, vectorized=True):
        if self.active is None or self.active["variant"] != eq.CAPPED:
            return super().run_rows(rows, vectorized)
        rec = self.active
        rec["requests"].append(len(rows))
        if rows and "root" not in rec:
            rec["root"] = eq.state_key(rows[0])
            rec["root_ply"] = rows[0]["ply"]
        out = np.zeros((len(rows), 1 + self.worker.L), dtype=np.float32)
        packing = gpu = 0
        for i, row in enumerate(rows):
            if len(rec["graphs"]) < eq.QUOTA:
                value, p, g = self.worker.run_rows([row], vectorized)
                dev.require(rec["graphs"][-1] == [1, 1], "not a Tier-1 launch")
                rec.setdefault("nn_slices", []).append([eq.state_key(row)])
                out[i] = value[0]
                packing += p
                gpu += g
            else:
                width = len(row["legal"])
                dev.require(0 < width <= self.worker.L, "invalid legal count")
                out[i, 1 : width + 1] = 1.0 / width
                rec["uniform_rows"] += 1
        return out, packing, gpu


@contextmanager
def serial_adapter():
    original = eq.Meter
    try:
        eq.Meter = SerialMeter
        yield
    finally:
        eq.Meter = original


def check_singletons(rows):
    for r in rows:
        c = r["counter"]
        dev.require(
            c["variant"] == eq.CAPPED
            and c["real_rows"] == min(eq.QUOTA, c["offered"])
            and c["graphs"] == [[1, 1]] * c["real_rows"]
            and c["slots"] == c["real_rows"],
            "tier or row accounting mismatch",
        )


def main():
    target = eq.TARGET / "serial"
    dev.require(
        target.resolve() == target and not target.is_relative_to(dev.RUN),
        "unsafe output",
    )
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=target, prefix="run-"))
    print(out, flush=True)
    raw = out / "rows.jsonl"
    result = dict(
        **dev.DEV,
        status="INCOMPLETE",
        quota=eq.QUOTA,
        binary_sha256=dev.BINARY,
        source_sha256=dev.digest(Path(__file__)),
        meter_sha256=dev.digest(Path(eq.__file__)),
        asset_inventory=dev.INVENTORY,
        worker_sha256=dev.WORKER,
        variant_note="Native unchanged. Capped arm uses only Tier-1 launches, excess uniform and zero.",
    )
    try:
        dev.require(dev.digest(dev.BIN) == dev.BINARY, "RC drift")
        with dev.lease(), serial_adapter():
            inventory = dev.load_assets()
            import torch

            dev.require(torch.cuda.is_available(), "CUDA required")
            result["gpu"] = torch.cuda.get_device_name()
            records = eq.collect(raw, inventory)
        check_singletons(records[eq.CAPPED])
        for variant in records:
            summary = eq.summarize(records[variant])
            result[variant] = summary
            allowed = (
                {"unequal_rows", "under_quota"}
                if variant == eq.CAPPED
                else {"unequal_rows"}
            )
            dev.require(
                not (set(summary["exclusion_reasons"]) - allowed),
                "invalid metering or repeat",
            )
        dev.require(
            all(
                a["counter"]["root"] == b["counter"]["root"]
                and a["request"] == b["request"]
                for a, b in zip(records[eq.NATIVE], records[eq.CAPPED], strict=True)
            ),
            "input mismatch",
        )
        result["histories"] = dev.audit_positions(
            records[eq.NATIVE] + records[eq.CAPPED]
        )
        capped = result[eq.CAPPED]
        dev.require(
            capped["valid_groups"] > 0
            and capped["valid_groups"] == capped["same_slots_given_valid"],
            "quota or slots",
        )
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
