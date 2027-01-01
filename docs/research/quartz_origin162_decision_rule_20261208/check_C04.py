#!/usr/bin/env python3
"""C04 check: the retraining decision (R06/R07 rule from C03) and the side split of the tie-rule effect in the seven
value-biased lanes, from the R02 calibration pilot (128 roots per lane; frozen network; side = parity of the history
length; the value-favoured side is the side with the larger median raw value on the training rows, C03)."""

import json

import numpy as np

import common162 as C

SEVEN = (
    "go13_cn",
    "go13_kr",
    "go19_cn",
    "go19_jp",
    "go19_kr",
    "gomoku15_caro",
    "rapfi15",
)


def main():
    c03 = C.read(C.D / "C03_CHECK.json")["checks"]
    pilot = C.read(C.RUN / "probe162" / "R02_PILOT162.json")
    out, problems = (
        {
            "retrain": c03["rule"]["retrain"],
            "lanes_with_headroom": c03["rule"]["lanes_with_headroom"],
        },
        [],
    )
    sides = {}
    for lane in SEVEN:
        vb = c03["value_by_side"][lane]
        favoured = 0 if vb["parity0"]["raw_value"] > vb["parity1"]["raw_value"] else 1
        raw = pilot["lanes"][lane]["raw"]
        par = np.asarray(raw["parity"])
        rec = {"favoured_side": favoured}
        for n in (32, 128):
            for name, side in (("favoured", favoured), ("other", 1 - favoured)):
                m = par == side
                last = np.asarray(raw[f"last_N{n}"])[m]
                rec[f"{name}_N{n}"] = dict(
                    roots=int(m.sum()),
                    tied_share=float(np.mean(np.asarray(raw[f"tied_N{n}"])[m] > 1)),
                    one_visit_tie_share=float(
                        np.mean(
                            (np.asarray(raw[f"tied_N{n}"])[m] > 1)
                            & (np.asarray(raw[f"top_N{n}"])[m] <= 1)
                        )
                    ),
                    last=float(last.mean()),
                    hybrid_minus_last=float(
                        (np.asarray(raw[f"hybrid_N{n}"])[m] - last).mean()
                    ),
                    prior_minus_last=float(
                        (np.asarray(raw[f"prior_N{n}"])[m] - last).mean()
                    ),
                )
        sides[lane] = rec
    out["sides"] = sides
    for n in (32, 128):
        for name in ("favoured", "other"):
            out[f"seven_mean_{name}_N{n}"] = dict(
                hybrid_minus_last=float(
                    np.mean(
                        [sides[l][f"{name}_N{n}"]["hybrid_minus_last"] for l in SEVEN]
                    )
                ),
                tied_share=float(
                    np.mean([sides[l][f"{name}_N{n}"]["tied_share"] for l in SEVEN])
                ),
                one_visit_tie_share=float(
                    np.mean(
                        [sides[l][f"{name}_N{n}"]["one_visit_tie_share"] for l in SEVEN]
                    )
                ),
            )
    if out["retrain"]:
        problems.append("C04 expected no retraining under the rule; C03 says retrain")
    final = dict(stage="C04", checks=out, problems=problems, **{"pass": not problems})
    C.write(C.RUN / "pending_stage_drafts" / "C04_CHECK.json", final)
    print(
        "C04_CHECK",
        json.dumps({k: v for k, v in out.items() if k != "sides"}, indent=1),
    )
    for lane in SEVEN:
        s = sides[lane]
        print(
            lane,
            "fav",
            s["favoured_side"],
            {
                k: (round(v["tied_share"], 2), round(v["hybrid_minus_last"], 4))
                for k, v in s.items()
                if k != "favoured_side"
            },
        )


if __name__ == "__main__":
    main()
