#!/usr/bin/env python3
"""Origin165 R01 probe: quantify Chinese-rules Go komi Z2 symmetry breaking and White pass collapse."""

import gzip
import json
import struct
from pathlib import Path

import numpy as np

import engine165 as E

GO_LANES = (
    "go5_cn",
    "go9_cn",
    "go9_jp",
    "go9_kr",
    "go13_cn",
    "go13_jp",
    "go13_kr",
    "go19_cn",
)


def load_mlp(path):
    raw = Path(path).read_bytes()
    d_in, hid, n_act = struct.unpack_from("<III", raw, 8)
    off = 20

    def rd(n):
        nonlocal off
        a = np.frombuffer(raw, dtype=np.float32, count=n, offset=off).astype(np.float64)
        off += 4 * n
        return a

    w1 = rd(hid * d_in).reshape(hid, d_in)
    b1 = rd(hid)
    wp = rd(n_act * hid).reshape(n_act, hid)
    bp = rd(n_act)
    wv = rd(hid)
    bv = float(rd(1)[0])
    return dict(w1=w1, b1=b1, wp=wp, bp=bp, wv=wv, bv=bv, actions=n_act)


def eval_net(net, x, legal, plys, ply_end):
    z = np.maximum(0.0, x @ net["w1"].T + net["b1"])
    logits = z @ net["wp"].T + net["bp"]
    val = np.tanh(z @ net["wv"] + net["bv"])
    ok = legal >= 0
    g = np.where(ok, np.take_along_axis(logits, np.where(ok, legal, 0), 1), -1e30)
    top_slot = g.argmax(1)
    top_act = np.take_along_axis(legal, top_slot[:, None], 1)[:, 0]
    pass_id = net["actions"] - 1
    early = plys < ply_end
    late = plys >= ply_end
    par = plys % 2
    return dict(
        v_p0=float(val[par == 0].mean()),
        v_p1=float(val[par == 1].mean()),
        v_gap_p1_minus_p0=float(val[par == 1].mean() - val[par == 0].mean()),
        pass_top1_all=float((top_act == pass_id).mean()),
        pass_top1_midgame=float((top_act[early] == pass_id).mean())
        if early.any()
        else 0.0,
        pass_top1_endgame=float((top_act[late] == pass_id).mean())
        if late.any()
        else 0.0,
    )


def main():
    out = dict(
        schema="origin165_r01_chinese_komi_diag/v1",
        lanes={},
        producer_sha256=E.sha(__file__),
    )
    ply_ends = {
        "go5_cn": 18,
        "go9_cn": 55,
        "go9_jp": 55,
        "go9_kr": 55,
        "go13_cn": 110,
        "go13_jp": 110,
        "go13_kr": 110,
        "go19_cn": 220,
    }
    for lane in GO_LANES:
        tr = np.load(E.OUT159 / "data" / lane / "train.npz")
        tr_rows = json.load(
            gzip.open(E.OUT159 / "data" / lane / "train.rows.json.gz", "rt")
        )
        te = np.load(E.OUT159 / "data" / lane / "test.npz")
        te_rows = json.load(
            gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt")
        )
        tr_plys = np.array([len(r["history"]) for r in tr_rows])
        te_plys = np.array([len(r["history"]) for r in te_rows])
        tr_v = tr["value"]
        pass_id = int(E.model_identity(E.frozen_model(lane))["n_actions"]) - 1
        pass_p = (tr["policy"] * (tr["legal"] == pass_id)).sum(1)

        frozen_net = load_mlp(E.frozen_model(lane))
        rep164_path = E.repaired164_model(lane)
        rep164_net = load_mlp(rep164_path)
        pe = ply_ends[lane]

        g_path = E.RUN164 / "games164" / f"{lane}.json.gz"
        g = json.load(gzip.open(g_path, "rt"))
        v5_recs = [r for r in g["records"] if "frozen32" in r["matchup"]]
        term = [r for r in v5_recs if r["candidate_outcome"] is not None]
        tb = [
            0.5 * (r["candidate_outcome"] + 1.0)
            for r in term
            if r["candidate_player"] == 1
        ]
        tw = [
            0.5 * (r["candidate_outcome"] + 1.0)
            for r in term
            if r["candidate_player"] == -1
        ]
        ta = [0.5 * (r["candidate_outcome"] + 1.0) for r in term]
        cp = sum(r["pass_moves"]["candidate"] for r in v5_recs) / max(
            1, sum(r["total_moves"]["candidate"] for r in v5_recs)
        )
        bp = sum(r["pass_moves"]["baseline"] for r in v5_recs) / max(
            1, sum(r["total_moves"]["baseline"] for r in v5_recs)
        )
        cp_b = sum(
            r["pass_moves"]["candidate"] for r in v5_recs if r["candidate_player"] == 1
        ) / max(
            1,
            sum(
                r["total_moves"]["candidate"]
                for r in v5_recs
                if r["candidate_player"] == 1
            ),
        )
        cp_w = sum(
            r["pass_moves"]["candidate"] for r in v5_recs if r["candidate_player"] == -1
        ) / max(
            1,
            sum(
                r["total_moves"]["candidate"]
                for r in v5_recs
                if r["candidate_player"] == -1
            ),
        )

        # Check regen164/regen163 source metadata if present
        regen_src = "none"
        regen_v = None
        for rdir, tag in (
            (E.RUN164 / "regen164" / lane / "REGEN164.json", "origin164_flipped"),
            (E.RUN163 / "regen163" / lane / "REGEN163.json", "origin163_unflipped"),
        ):
            if rdir.exists():
                rd = E.read(rdir)
                regen_src = tag
                regen_v = dict(
                    p0=rd["train"]["val_mean_p0"],
                    p1=rd["train"]["val_mean_p1"],
                    fanout=rd["train"]["fanout_share"],
                )
                break

        out["lanes"][lane] = dict(
            ply_end=pe,
            repair_provenance=regen_src,
            repaired164_sha256=E.sha(rep164_path),
            train_out159_v_p0=float(tr_v[tr_plys % 2 == 0].mean()),
            train_out159_v_p1=float(tr_v[tr_plys % 2 == 1].mean()),
            train_pass_p_midgame=float(pass_p[tr_plys < pe].mean())
            if (tr_plys < pe).any()
            else 0.0,
            train_pass_p_endgame=float(pass_p[tr_plys >= pe].mean())
            if (tr_plys >= pe).any()
            else 0.0,
            regen_stats=regen_v,
            test_frozen=eval_net(frozen_net, te["x"], te["legal"], te_plys, pe),
            test_rep164=eval_net(rep164_net, te["x"], te["legal"], te_plys, pe),
            c09_v5_origin164=dict(
                terminal_games=len(term),
                total_games=len(v5_recs),
                score_black=float(np.mean(tb)) if tb else None,
                score_white=float(np.mean(tw)) if tw else None,
                score_all=float(np.mean(ta)) if ta else None,
                white_minus_black=(
                    float(np.mean(tw) - np.mean(tb)) if (tb and tw) else None
                ),
                cand_pass_share=float(cp),
                base_pass_share=float(bp),
                pass_ratio_cand_over_base=float(cp / max(bp, 1e-9)),
                cand_pass_share_black=float(cp_b),
                cand_pass_share_white=float(cp_w),
                mean_plies=float(np.mean([r["plies"] for r in v5_recs])),
            ),
        )
    out["cn_blocker_summary"] = {
        lane: dict(
            score_black=out["lanes"][lane]["c09_v5_origin164"]["score_black"],
            score_white=out["lanes"][lane]["c09_v5_origin164"]["score_white"],
            score_all=out["lanes"][lane]["c09_v5_origin164"]["score_all"],
            pass_ratio=out["lanes"][lane]["c09_v5_origin164"][
                "pass_ratio_cand_over_base"
            ],
            test_rep164_midgame_pass=out["lanes"][lane]["test_rep164"][
                "pass_top1_midgame"
            ],
            repair_provenance=out["lanes"][lane]["repair_provenance"],
        )
        for lane in ("go9_cn", "go13_cn")
    }
    E.write(E.RUN / "theory165" / "CHINESE_KOMI_DIAG165.json", out)
    print("R01_DIAG_DONE", json.dumps(out["cn_blocker_summary"], indent=2))


if __name__ == "__main__":
    main()
