#!/usr/bin/env python3
"""Independent check of C05: per-lane timing ratios recomputed from the raw panel (min over repeats, geometric mean
over roots), decision identity of the value-identical arms, and the concurrency probe medians (v2 vs lazy)."""

import json
import statistics as st

import numpy as np

import common162 as C
import engine162 as E


def main():
    t = C.read(E.RUN / "timing162" / "TIMING162.json")
    problems, lanes = [], {}
    for lane in E.lanes():
        a = np.load(E.RUN / "timing162" / f"{lane}.npz")
        proc = {
            arm: a[f"process__{arm}"].min(axis=2).astype(float)
            for arm in ("b162_V2", "b162_lazy")
        }
        r32 = float(
            np.exp(np.mean(np.log(proc["b162_V2"][:, 0] / proc["b162_lazy"][:, 0])))
        )
        r128 = float(
            np.exp(np.mean(np.log(proc["b162_V2"][:, 1] / proc["b162_lazy"][:, 1])))
        )
        same = bool(
            all(
                (a[f"chosen__{arm}"] == a["chosen__b161_V2"]).all()
                for arm in ("b162_V2", "b162_lazy")
            )
        )
        if (
            abs(r32 - t["per_lane"][lane]["ratio_lazy_process_N32"]) > 1e-9
            or abs(r128 - t["per_lane"][lane]["ratio_lazy_process_N128"]) > 1e-9
        ):
            problems.append(("ratio", lane))
        if not same:
            problems.append(("decisions", lane))
        lanes[lane] = dict(
            r32=r32, r128=r128, buckets=t["per_lane"][lane]["buckets_median"]
        )
    probe = {}
    for arm in ("_c05", "_lazy_c05"):
        for copies in (1, 8, 16):
            path = E.RUN / "probe162" / "entryperf" / f"c{copies}{arm}.json"
            if path.exists():
                d = C.read(path)
                probe[f"{'_lazy' if 'lazy' in arm else '_v2'}_c{copies}"] = dict(
                    entry_median_ns=st.median(
                        r["init_median_ns"] for r in d["results"]
                    ),
                    process_median_ns=st.median(
                        r.get("process_median_ns", 0) for r in d["results"]
                    ),
                    copies=len(d["results"]),
                    loadavg_start=d["loadavg_start"],
                )
    out = dict(
        ratios={
            k: dict(ratio=v["ratio"], ci95=v["ci95"], lower95=v["lower95_one_sided"])
            for k, v in t["ratios"].items()
        },
        lanes=lanes,
        probe=probe,
    )
    for copies in (1, 8, 16):
        a, b = probe.get(f"_v2_c{copies}"), probe.get(f"_lazy_c{copies}")
        if a and b:
            out[f"entry_lazy_over_v2_c{copies}"] = (
                b["entry_median_ns"] / a["entry_median_ns"]
            )
            out[f"process_lazy_over_v2_c{copies}"] = (
                b["process_median_ns"] / a["process_median_ns"]
                if a["process_median_ns"]
                else None
            )
    final = dict(stage="C05", checks=out, problems=problems, **{"pass": not problems})
    C.write(C.RUN / "pending_stage_drafts" / "C05_CHECK.json", final)
    print("C05_CHECK", json.dumps(dict(passed=not problems, problems=problems)))
    print(json.dumps({k: v for k, v in out.items() if k != "lanes"}, indent=1)[:4000])


if __name__ == "__main__":
    main()
