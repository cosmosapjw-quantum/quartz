#!/usr/bin/env python3
"""One bounded integrity pass over completed external receipts; zero new searches."""

import collections, json, sys
import external151 as x


def family(lane):
    if lane.startswith(("gomoku", "rapfi")):
        return "Gomoku"
    if lane.startswith("go"):
        return "Go"
    if lane.startswith("chess"):
        return "Chess"
    return {"tictactoe": "TTT", "gravity_connect4": "C4", "hex5": "Hex"}[lane]


def transcript_digest(config, history):
    blob = json.dumps(
        {"config": config, "typed_history": history},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode()
    h = 0xCBF29CE484222325
    for b in blob:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return format(h, "016x")


def main():
    plan = json.loads((x.OUT / "PLAN.json").read_text())
    x.verify_plan(plan)
    rows = []
    errors = []
    by_family = {}
    by_engine = {}
    by_arm = {}

    def tally(dst, key, r):
        d = dst.setdefault(
            key,
            {
                "N": 0,
                "W": 0,
                "D": 0,
                "L": 0,
                "unscored": 0,
                "statuses": {},
                "physical_evaluator_calls_observed": 0,
                "incomplete_nn_receipts": 0,
            },
        )
        d["N"] += 1
        v = r["native_wdl"]
        if v is None:
            d["unscored"] += 1
        else:
            d[{-1.0: "L", 0.0: "D", 1.0: "W"}[v]] += 1
        s = r["status"]
        d["statuses"][s] = d["statuses"].get(s, 0) + 1
        d["physical_evaluator_calls_observed"] += r.get("physical_evaluator_calls", 0)
        d["incomplete_nn_receipts"] += int(
            not r.get("physical_evaluator_calls_complete", False)
        )

    for c in plan["cells"]:
        p = x.OUT / (c["id"] + ".json")
        if not p.exists():
            raise RuntimeError(
                "all planned games required before final audit: " + str(p)
            )
        r = json.loads(p.read_text())
        issues = []

        def check(ok, msg):
            if not ok:
                issues.append(msg)

        check(r["plan_sha256"] == x.sha(x.OUT / "PLAN.json"), "plan hash")
        check(r["binary_sha256"] == plan["locks"][str(x.BIN)], "binary hash")
        check(
            r["model_sha256"] == plan["locks"][str(x.model_path(c["lane"]))],
            "model hash",
        )
        check(r["cell"] == c, "cell identity")
        operations = r.get("native_operations", [])
        check(
            all(
                "operation_process_cpu_ns" in q["receipt"]
                and "operation_wall_ns" in q["receipt"]
                for q in operations
            ),
            "operation clocks missing",
        )
        checks = [
            q["receipt"]
            for q in operations
            if q["cmd"] == "search" and q["receipt"].get("ok")
        ]
        check(
            sum(q["search"]["evaluator_calls"] for q in checks)
            == r.get("physical_evaluator_calls", 0),
            "NN rows sum",
        )
        for q in checks:
            sr = q["search"]
            check(
                sr["arm_semantics"] == plan["native_arms"][c["arm"]],
                "native arm semantics",
            )
            check(sr["requested_iters"] == 16, "native requested budget")
            check(
                q["operation_process_cpu_ns"] >= sr["process_cpu_ns"],
                "nested CPU exceeds complete operation",
            )
            check(
                q["operation_wall_ns"] >= sr["wall_ns"],
                "nested wall exceeds complete operation",
            )
        for q in operations:
            s = q["receipt"]
            if s.get("ok") and "history" in s:
                check(
                    s["history_digest"] == transcript_digest(s["config"], s["history"]),
                    "independent transcript digest",
                )
                check(
                    s["state_version"] == len(s["history"]),
                    "state version/history length",
                )
        hist = list(plan["openings"][c["lane"]])
        ref = None
        if c["lane"] in ["tictactoe", "gravity_connect4", "hex5"]:
            ref = x.spiel_game(c["lane"]).new_initial_state()
            for a in hist:
                ref.apply_action(a)
        for m in r["moves"]:
            a = m["action"]["move_id"]
            hist.append(a)
            after = m["after"]
            check(after["history"] == hist, "per-move typed history")
            check(after["state_version"] == len(hist), "per-move version")
            if m["native_turn"]:
                check(
                    m["receipt"]["native_search"]["chosen"] == m["action"],
                    "typed chosen move",
                )
            if ref is not None:
                if a not in ref.legal_actions():
                    issues.append("independent OpenSpiel illegal move")
                else:
                    ref.apply_action(a)
                    try:
                        x.check_referee(ref, after)
                    except x.RuleError as e:
                        issues.append(str(e))
        check(r.get("history") == hist, "complete reported move ledger")
        final = r.get("final_native_state")
        if final:
            check(final["history"] == hist, "final native history")
            check(
                final["history_digest"] == transcript_digest(final["config"], hist),
                "final digest",
            )
        if r["status"].startswith("TERMINAL"):
            check(final is not None and final["terminal"], "terminal receipt required")
            source = (
                r["adjudication"]["outcome_first"]
                if r["status"] == "TERMINAL_GNU_ADJUDICATED"
                else final["outcome_first"]
            )
            check(
                r["native_wdl"] == source * r["candidate_player_sign"],
                "WDL perspective/source",
            )
        elif r["status"] != "EXTERNAL_RESIGNATION":
            check(r["native_wdl"] is None, "unscored failure/censor")
        if r["status"] == "TERMINAL_GNU_ADJUDICATED":
            check(
                r["adjudication"].get("board_agreement") is True,
                "Go final board not verified",
            )
        if issues:
            errors.append({"id": c["id"], "issues": issues})
        rows.append(
            {
                "id": c["id"],
                "status": r["status"],
                "native_wdl": r["native_wdl"],
                "path": str(p),
                "sha256": x.sha(p),
                "integrity_issues": issues,
            }
        )
        tally(by_family, family(c["lane"]), r)
        tally(by_engine, c["engine"], r)
        tally(by_arm, c["arm"], r)
    x.verify_plan(plan)
    out = {
        "schema": "quartz_origin151_external_audit_v1",
        "status": "PASS" if not errors else "FAIL",
        "planned": len(plan["cells"]),
        "executed": len(rows),
        "plan_sha256": x.sha(x.OUT / "PLAN.json"),
        "binary_sha256": plan["locks"][str(x.BIN)],
        "new_searches": 0,
        "new_games": 0,
        "runtime_observation": {
            "python_executable": sys.executable,
            "python_sha256": x.sha(sys.executable),
            "python_version": sys.version,
            "pyspiel_extension_path": __import__("pyspiel").__file__,
            "pyspiel_extension_sha256": x.sha(__import__("pyspiel").__file__),
            "identity_timing": "observed at completed-receipt audit; wheel was locked before games",
        },
        "by_family": by_family,
        "by_engine": by_engine,
        "by_arm": by_arm,
        "errors": errors,
        "receipts": rows,
        "limits": [
            "Integrity and exact transcript checks do not establish playing-strength superiority.",
            "Go adjudication remains engine judgment; native raw scores are retained separately.",
            "Four games per configuration repeat one opening with two colors; no independent-domain pooling.",
        ],
    }
    x.save(x.D / "EXTERNAL_AUDIT151.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "receipts"}, sort_keys=True))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
