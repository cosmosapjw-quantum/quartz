from checkpoint149 import *
from run149 import env
from external149 import pyspiel, replay, minimax, c4
from metrics149 import check140
from statistics import mean
from collections import Counter
import concurrent.futures as cf

G = {
    "tictactoe": pyspiel.load_game("tic_tac_toe"),
    "hex5": pyspiel.load_game("hex(board_size=5,swap=False)"),
    "gravity_connect4": pyspiel.load_game("connect_four"),
}


def execute(l):
    raw = RUN / f"probe_{l}.jsonl"
    log = RUN / f"probe_{l}.stderr.log"
    argv = [str(RUN / "mcts_demo149"), "--hetero149", l, "probe"]
    assert not raw.exists()
    with raw.open("w") as f, log.open("w") as e:
        z = subprocess.run(argv, cwd=ROOT, env=env, stdout=f, stderr=e, timeout=120)
    rows = [json.loads(s) for s in raw.open()]
    assert z.returncode == 0 and len(rows) == 96
    out = []
    for r in rows:
        b, f = r["PB"], r["PF"]
        check140(b)
        check140(f)
        assert b["legal"] == f["legal"] == r["legal"]
        u, v = b["allocation141"], f["allocation141"]
        assert len(u) == len(v) <= 1
        if u:
            x, y = u[0], v[0]
            assert all(
                x[k] == y[k]
                for k in (
                    "rows",
                    "scores",
                    "chosen",
                    "horizon",
                    "prefix_calls",
                    "prefix_visits",
                    "intervention",
                )
            )
            assert (
                x["prefix_visits"] == 12
                and len(x["actual_steps"])
                == len(y["actual_steps"])
                == len(x["debits"])
                == len(y["debits"])
                == 4
            )
            assert all(m in (0, 1) for m in x["debits"] + y["debits"])
            if y["intervention"] is not None:
                assert y["actual_steps"] == [y["intervention"]] * 4
            assert (
                sum(x["debits"]) + x["prefix_calls"] <= b["evals"]
                and sum(y["debits"]) + y["prefix_calls"] <= f["evals"]
            )
        else:
            assert b["best"] == f["best"] and b["evals"] == f["evals"]
        s = replay(G[l], r["history"])
        assert list(s.legal_actions()) == r["legal"]
        vv = None
        source = None
        failure = None
        if l == "tictactoe" or l == "hex5" and len(s.legal_actions()) <= 6:
            vv = {str(a): v for a, v in zip(r["legal"], minimax(s))}
            source = "OpenSpiel exhaustive minimax"
        elif l == "gravity_connect4" and len(r["history"]) >= 28:
            try:
                ref = c4(r)
                assert ref["status"] == "OK"
                vv = ref["values"]
                source = ref["engine"]
            except Exception as e:
                failure = repr(e)[:1000]
        if vv is not None:
            assert set(map(int, vv)) == set(r["legal"])
            for q in (b, f):
                assert all(
                    lo <= vv[str(a)] <= hi
                    for a, (lo, hi) in zip(q["legal"], q["bounds"])
                )
        cost = lambda q: (
            q["thread_cpu_ns"]
            + q["child_cpu_ns"]
            + q["audit_cpu_ns"]
            + q["export_cpu_ns"]
            + q["encoding_cpu_ns"]
        )
        out.append(
            dict(
                lane=l,
                family=r["family"],
                history=r["history"],
                reached=bool(u),
                actual_intervention=bool(u and v[0]["intervention"] is not None),
                bellman_positive=bool(u and u[0]["chosen"] is not None),
                same_block_debit=bool(u and sum(u[0]["debits"]) == sum(v[0]["debits"])),
                matched=b["evals"] == f["evals"],
                changed=b["best"] != f["best"],
                evals=[b["evals"], f["evals"]],
                cpu=[cost(b), cost(f)],
                values=vv,
                source=source,
                error=failure,
                regret=None
                if vv is None
                else [max(vv.values()) - vv[str(q["best"])] for q in (b, f)],
                state_value=None if vv is None else max(vv.values()),
            )
        )
    return dict(
        lane=l,
        raw=raw.name,
        raw_sha=sha(raw),
        stderr=log.name,
        stderr_sha=sha(log),
        argv=argv,
        rows=out,
    )


def main():
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        out = list(ex.map(execute, G))
    s = {}
    for z in out:
        a = z["rows"]
        b = [
            r
            for r in a
            if r["reached"]
            and r["actual_intervention"]
            and r["matched"]
            and r["values"] is not None
        ]
        s[z["lane"]] = dict(
            roots=len(a),
            reached=sum(r["reached"] for r in a),
            actual_intervention=sum(r["actual_intervention"] for r in a),
            physical_matched=sum(r["matched"] for r in a),
            block_debit_matched=sum(r["same_block_debit"] for r in a),
            changed=sum(r["changed"] for r in a),
            exact_labels=sum(r["values"] is not None for r in a),
            exact_active_matched=len(b),
            regret=[sum(r["regret"][i] for r in b) for i in range(2)],
            changed_exact_matched=sum(r["changed"] for r in b),
            cpu_ratio=sum(r["cpu"][1] for r in b) / max(1, sum(r["cpu"][0] for r in b))
            if b
            else None,
            classes=dict(
                Counter(
                    str(r["state_value"]) for r in a if r["state_value"] is not None
                )
            ),
        )
    write(
        D / "PROBE149.json",
        dict(
            results=out,
            summary=s,
            scope="actual same root prefix12, 4 ordinary vs forced iterations, ordinary continuation to cap32. Compare exact label subset with equal actual physical calls; no artificial matched resampling or selection; Pons late gravity roots only; late Hex <=6 remaining cells; actual reachable history. Fallback most visited nonterminal branch if Bellman scores zero; not calibrated posterior.",
        ),
    )
    print("PROBE", s, flush=True)


if __name__ == "__main__":
    main()
