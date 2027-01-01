#!/usr/bin/env python3
"""Independent machine check for Origin165 C01."""

import sys
import common165 as C
import engine165 as E


def main():
    c = E.read(E.RUN / "CONTRACT165.json")
    ok = (
        c["parent_head"] == C.PARENT
        and c["binary164_sha256"] == E.BINARY164_SHA
        and c["predictions_count"] == 15
        and c["predictions_frozen_sha256"] == E.sha(C.D / "PREDICTIONS165_FROZEN.json")
        and c["lanes_count"] == 23
        and len(c["inherited_repair14_sha256"]) == 14
        and len(c["abinitio_lanes"]) == 8
        and c["external_runtimes_count"] == 8
        and c["gpu"]["cuda"] is True
        and c["gpu"]["free_mib"] >= 6000.0
    )
    out = dict(
        stage="C01",
        pass_=ok,
        contract_sha256=E.sha(E.RUN / "CONTRACT165.json"),
        gpu_name=c["gpu"]["name"],
        gpu_free_mib=c["gpu"]["free_mib"],
        host_load1=c["host_loadavg"][0],
        predictions_sha256=c["predictions_frozen_sha256"],
    )
    out["pass"] = bool(out.pop("pass_"))
    C.write(C.RUN / "pending_stage_drafts" / "C01_CHECK.json", out)
    print("CHECK165 C01:", out["pass"])
    if not out["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
