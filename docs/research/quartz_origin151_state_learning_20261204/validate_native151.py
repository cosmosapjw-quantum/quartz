#!/usr/bin/env python3
"""Release-protocol regression receipts; these queries are not benchmark games."""

from pathlib import Path
import hashlib, json, time
import external151 as x


def main():
    folder = x.RUN / "native_api_validation"
    folder.mkdir(parents=True, exist_ok=True)
    n = x.Native(folder / "protocol.jsonl")
    receipt = {
        "schema": "quartz_origin151_native_validation_v1",
        "binary_sha256": x.sha(x.BIN),
        "tests": [],
        "benchmark_games": 0,
    }

    def passed(name, **kw):
        receipt["tests"].append({"name": name, "status": "PASS", **kw})

    try:
        deadline = time.monotonic() + 60
        cap = n.req({"cmd": "capabilities"}, deadline)
        assert len(cap["lanes"]) == 23
        for lane in cap["lanes"]:
            s = n.open(lane, [], deadline, features=True)
            assert len(s["x256"]) == 256 and len(s["legal"]) > 0 and not s["terminal"]
            n.req({"cmd": "close", "session_id": s["session_id"]}, deadline)
        n.state = None
        passed("all_23_lanes_explicit_state_features")
        s = n.open("tictactoe", [], deadline)
        digest = s["history_digest"]
        for arm in ["baseline", "candidate"]:
            r = n.search(arm, x.model_path("tictactoe"), 15101, deadline)
            assert r["chosen"]["move_id"] in [m["move_id"] for m in s["legal"]]
            assert r["evaluator_calls"] >= 1
            assert r["model_load_cpu_ns"] <= r["process_cpu_ns"]
            assert r["model_load_wall_ns"] <= r["wall_ns"]
        q = n.req({"cmd": "inspect", "session_id": s["session_id"]}, deadline)
        assert q["history_digest"] == digest
        passed("same_state_two_search_arms_accounted")
        try:
            n.req(
                {
                    "cmd": "step",
                    "session_id": s["session_id"],
                    "state_version": 9,
                    "move_id": 0,
                },
                deadline,
            )
            raise AssertionError("stale action accepted")
        except x.RuleError as e:
            assert "STALE_STATE_VERSION" in str(e)
        q = n.req({"cmd": "inspect", "session_id": s["session_id"]}, deadline)
        assert q["history_digest"] == digest
        passed("stale_request_atomic")
        n.req({"cmd": "close", "session_id": s["session_id"]}, deadline)
        h = [
            40,
            39,
            48,
            74,
            30,
            65,
            38,
            54,
            67,
            4,
            24,
            41,
            50,
            43,
            61,
            66,
            76,
            13,
            11,
            56,
            58,
            12,
            20,
            69,
            25,
            36,
            46,
            2,
            22,
            0,
            14,
            78,
            70,
            10,
            45,
            52,
            60,
            15,
            5,
            27,
            28,
            9,
            21,
            51,
            33,
            16,
            7,
            32,
            42,
            26,
            35,
            81,
        ]
        s = n.open("go9_cn", h, deadline)
        q = n.req(
            {
                "cmd": "certify",
                "session_id": s["session_id"],
                "state_version": 52,
                "max_depth": 1,
                "node_cap": 10000,
                "include_features": True,
            },
            deadline,
        )
        i = [m["move_id"] for m in q["legal"]].index(81)
        assert q["proof"]["child_exact"][i] == -1.0
        assert [
            m["move_id"] for m in q["proof"]["legacy_default_false_winning_moves"]
        ] == [81]
        z = n.step(81, deadline)
        assert z["terminal"] and z["outcome_first"] == -1.0 and z["legal"] == []
        r = n.search("candidate", x.model_path("go9_cn"), 15101, deadline)
        assert (
            r["chosen"] is None
            and r["evaluator_calls"] == 0
            and r["model_load_policy"] == "skipped_terminal"
        )
        passed(
            "go_losing_second_pass_explicit_terminal_and_corrected_certificate",
            native_scores=z["metadata"]["native_scores"],
        )
        n.req({"cmd": "close", "session_id": z["session_id"]}, deadline)
        s = n.req(
            {
                "cmd": "open",
                "lane": "chess960",
                "initial_options": {"fen": "4k3/8/8/8/8/8/8/5K1R w H - 0 1"},
            },
            deadline,
        )
        n.state = s
        aliases = [m for m in s["legal"] if m["display"] == "f1g1"]
        assert (
            len(aliases) == 2 and aliases[0]["policy_idx"] == aliases[1]["policy_idx"]
        )
        assert (
            aliases[0]["move_id"] != aliases[1]["move_id"]
            and aliases[0]["wire"] != aliases[1]["wire"]
        )
        try:
            n.req(
                {
                    "cmd": "step",
                    "session_id": s["session_id"],
                    "state_version": 0,
                    "action": {"display": "f1g1"},
                },
                deadline,
            )
            raise AssertionError("alias silently collapsed")
        except x.RuleError as e:
            assert "AMBIGUOUS_ACTION" in str(e)
        q = n.req({"cmd": "inspect", "session_id": s["session_id"]}, deadline)
        assert q["history_digest"] == s["history_digest"]
        passed("chess960_policy_alias_keeps_typed_identity", aliases=aliases)
        receipt["status"] = "PASS"
    except BaseException as e:
        receipt["status"] = "FAIL"
        receipt["error"] = repr(e)
        raise
    finally:
        n.close()
        receipt["operations"] = n.operations
        receipt["native_exitcode"] = n.p.p.returncode
        receipt["physical_evaluator_calls"] = sum(
            r["receipt"].get("search", {}).get("evaluator_calls", 0)
            for r in n.operations
        )
        receipt["operation_clocks_present"] = all(
            all(
                k in r["receipt"]
                for k in ["operation_process_cpu_ns", "operation_wall_ns"]
            )
            for r in n.operations
        )
        x.save(folder / "VALIDATION.json", receipt)
        x.save(x.D / "NATIVE_API_VALIDATION151.json", receipt)
        print(json.dumps({k: v for k, v in receipt.items() if k != "operations"}))


if __name__ == "__main__":
    main()
