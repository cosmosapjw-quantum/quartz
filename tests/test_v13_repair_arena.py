"""Real files through the production reader. No CUDA job or archived file writes."""

import gzip
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from tools.v13.arena_contract import load_stamp, require_load, shared_rounds
from tools.v13.opening_bank import _pick
from tools.v13.opening_contract import (
    LANES,
    identifier,
    schedule,
    orbit,
    load_bank,
    digest,
)
from tools.v13.replay_contract import transcripts, rules


@pytest.mark.parametrize("value", [5.0001, 15.66, 18.4, float("nan"), -1, None, True])
def test_low_load_fail_closed(value):
    data = dict(ok=True, seconds=60, mean_cpu_util_pct=5.0, mean_gpu_util_pct=5.0)
    require_load("low", data, 1)
    for k, v in [
        ("ok", False),
        ("seconds", 59),
        ("mean_gpu_util_pct", value),
        ("mean_cpu_util_pct", value),
    ]:
        with pytest.raises(ValueError):
            require_load("low", {**data, k: v}, 1)


def test_round_not_average(tmp_path):
    ready = tmp_path / "ready"
    ready.write_text(json.dumps(dict(pids=[os.getpid()])))
    a = load_stamp(ready)
    assert a["lo_ns"] <= a["hi_ns"] and a["clocks_ns"][0] > 0
    cpu = [dict(pid=i, physical=[0, i], core=i, duty=0.94) for i in (10, 11)]
    gpu = dict(
        epoch_ns=0,
        n=1024,
        k_burst=5,
        tf32=False,
        scratch_mib=12,
        period_ms=4,
        scheduled=40,
        issued=38,
        missed=2,
        issue_rate=0.95,
        missing_ranges=[[19, 21]],
    )
    report = dict(contract_ok=True, gpu=gpu, cpu=cpu)

    def snap(t):
        return dict(lo_ns=t, hi_ns=t, clocks_ns=[t * 9 // 10] * 2, pids=[10, 11])

    stamps = [[snap(0), snap(80_000_000)], [snap(80_000_000), snap(160_000_000)]]
    report["rounds"] = shared_rounds(report, stamps, 2)
    report["round_stamps"] = stamps
    require_load("shared", report, 2)
    gpu["missing_ranges"] = [[18, 20]]
    with pytest.raises(ValueError, match="GPU issue"):
        require_load("shared", report, 2)
    gpu["missing_ranges"] = [[19, 21]]
    stamps_skew = [
        [
            dict(lo_ns=0, hi_ns=0, clocks_ns=[0, 0], pids=[10, 11]),
            dict(
                lo_ns=80_000_000,
                hi_ns=80_000_000,
                clocks_ns=[80_016_000, 80_016_000],
                pids=[10, 11],
            ),
        ],
        [snap(80_000_000), snap(160_000_000)],
    ]
    assert shared_rounds(report, stamps_skew, 2)[0]["duty"] == [1.0002, 1.0002]
    stamps_over = [
        [
            dict(lo_ns=0, hi_ns=0, clocks_ns=[0, 0], pids=[10, 11]),
            dict(
                lo_ns=80_000_000,
                hi_ns=80_000_000,
                clocks_ns=[80_800_001, 80_000_000],
                pids=[10, 11],
            ),
        ],
        [snap(80_000_000), snap(160_000_000)],
    ]
    with pytest.raises(ValueError, match="CPU duty"):
        shared_rounds(report, stamps_over, 2)
    stamps[0][1]["clocks_ns"][0] -= 1
    with pytest.raises(ValueError, match="CPU duty"):
        require_load("shared", report, 2)


def test_no_reuse_or_fallback():
    assert orbit("gomoku7", [0, 1]) == orbit("gomoku7", [48, 47])
    assert orbit("go9_cn", [0, 81]) == orbit("go9_cn", [80, 81])
    with pytest.raises(ValueError, match="insufficient"):
        _pick("hex5", 2, 1, "g01_p8", 22, lambda *_: [0], set())
    pools = {l: [dict(opening_hash=i) for i in (1, 2, 3)] for l in LANES}

    def sample(k):
        return [
            s["opening_hash"]
            for s, _ in schedule(pools, k, "test", 20)
            if s["lane"] == "hex5"
        ]

    from tools.v13.c09_reanalyze import _expected_schedule

    assert list(schedule(pools, 30, "test", 20)) == list(
        _expected_schedule(pools, 30, "test", 20)
    )
    assert sample(30) == sample(30) != sample(31)
    assert any(x == y for x, y in zip(sample(30), sample(30)[1:]))


def test_exposure_digest_changed(tmp_path, monkeypatch):
    from tools.v13 import opening_contract as oc

    v12 = tmp_path / "v12.json"
    v12.write_text("{}")
    monkeypatch.setattr(oc, "V12_BANK", v12)
    old = tmp_path / "opening_bank_v13_old.json"
    m = [0, 1, 2, 3]
    op = dict(moves=m, opening_hash=identifier("hex5", m), open_plies=4)
    old.write_text(json.dumps(dict(bank={"g01_p8": {"hex5": [op]}})))
    bank = tmp_path / "opening_bank_v13_new.json"
    prior, inputs = oc.exposures(tmp_path, bank)
    roles = {
        r: {
            l: [dict(moves=m, opening_hash=identifier(l, m), open_plies=4)]
            for l in LANES
        }
        for r in oc.ROLES
    }
    bank.write_text(
        json.dumps(
            dict(
                schema="quartz_v13_opening_bank/2",
                k=10,
                exposure_inputs=inputs,
                bank=roles,
            )
        )
    )
    freeze = dict(
        opening_bank_filename=bank.name,
        opening_bank_sha256=digest(bank),
        confirmation_k=10,
    )
    with pytest.raises(ValueError, match="reused opening"):
        load_bank(tmp_path, freeze)
    old.write_text(old.read_text() + "\n")
    with pytest.raises(ValueError, match="changed exposure"):
        load_bank(tmp_path, freeze)


def fixture():
    lane = "tictactoe"
    hist = [0, 3, 1, 4, 2]
    op = dict(moves=[0], next_player=-1, opening_hash=identifier(lane, [0]))
    sched = dict(
        stratum="X",
        round=0,
        lane=lane,
        opening_hash=op["opening_hash"],
        first_rc_p1=True,
        seed=33,
    )
    games, rows = [], []
    q = dict(
        cmd="move",
        game=lane,
        controller_mode="quartz_prod",
        budget_scope="request",
        budget_us=8000,
        hard_budget=True,
        require_evaluator=True,
        include_visit_probs=False,
        budget_reserve_us=1250,
    )
    a = dict(
        controller_mode="quartz_prod",
        clock="wall",
        evaluator_loaded=True,
        budget_scope="request",
        budget_us=8000,
        budget_reserve_us=1250,
        evaluator_sha256="eval",
        observer_sha256="obs",
    )
    for sw in (0, 1):
        gid = f"g01_k3/X/0/{lane}/0/{sw}"
        games.append(
            dict(
                game_id=gid,
                round=0,
                lane=lane,
                pair=0,
                swap=sw,
                opening_hash=op["opening_hash"],
                open_plies=1,
                rc_player=(-1) ** sw,
                rc_is_p1=sw == 0,
                terminal=True,
                cap_hit=False,
                outcome_p1=1,
                score=1 - sw,
                moves=hist,
                rc_moves=2,
                ref_moves=2,
                rc_bin_sha256="rc",
                ref_bin_sha256="ref",
                evaluator_sha256="eval",
                observer_sha256="obs",
            )
        )
        for step in range(4):
            side = "rc" if (step + sw) % 2 else "ref"
            seq = 1 + len(rows)
            t = seq * 200_000_000
            rows.append(
                dict(
                    k=f"{gid}/{step}/{side}/{seq}",
                    s=side,
                    seq=seq,
                    r=0,
                    sw=sw,
                    l=lane,
                    ev="eval",
                    obs="obs",
                    binary=side,
                    t_send_mono_ns=t,
                    t_recv_mono_ns=t + 8_000_000,
                    rtt_ns=8_000_000,
                    request_wire=json.dumps(
                        dict(q, moves=hist[: step + 1], seed=33 + step)
                    ),
                    response_wire=json.dumps(
                        dict(
                            a,
                            chosen_idx=hist[step + 1],
                            next_is_terminal=step == 3,
                            next_outcome_p1=int(step == 3),
                            next_player=(-1) ** step,
                        )
                    ),
                )
            )
    return op, sched, games, rows


@pytest.mark.parametrize(
    "mutate",
    [
        "wrong_observer",
        "duplicate",
        "omitted_long",
        "forged",
        "swapped",
        "color",
        "orphan",
        "wrong_time",
        "wrong_opening",
        "forged_score",
        "wrong_model",
    ],
)
def test_file_mutations(tmp_path, mutate):
    op, sched, games, rows = fixture()

    def read():
        (tmp_path / "schedule.jsonl").write_text(json.dumps(sched) + "\n")
        (tmp_path / "games.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in games)
        )
        with gzip.open(tmp_path / "moves.jsonl.gz", "wt") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)

        def verify(lane, moves, idx, plies, players, outcome):
            if moves != [0, 3, 1, 4, 2] or outcome != 1:
                raise ValueError("bad game")

        return list(
            transcripts(
                tmp_path,
                [(sched, op)],
                "X",
                3,
                {"rc": "rc", "ref": "ref"},
                "eval",
                {"tictactoe": "obs"},
                None,
                verify,
            )
        )

    rows[1]["rtt_ns"] = 100_000_001
    rows[1]["t_recv_mono_ns"] = rows[1]["t_send_mono_ns"] + rows[1]["rtt_ns"]
    assert len(read()) == 2
    if mutate == "wrong_observer":
        rows[0]["obs"] = "bad"
    elif mutate == "duplicate":
        rows[1] = rows[0]
    elif mutate == "omitted_long":
        rows.pop(1)
    elif mutate == "forged":
        games[0]["terminal"] = False
    elif mutate == "swapped":
        games.reverse()
    elif mutate == "color":
        games[0]["rc_player"] = -1
    elif mutate == "orphan":
        rows.append(rows[-1])
    elif mutate == "wrong_time":
        rows[2]["rtt_ns"] += 1
    elif mutate == "wrong_opening":
        games[0]["opening_hash"] = "bad"
    elif mutate == "forged_score":
        games[0]["score"] = 0.5
    else:
        rows[2]["ev"] = "bad"
    with pytest.raises(ValueError):
        read()


OMOK_224_NO_LEGAL_BLACK = [
    9,
    139,
    107,
    221,
    1,
    2,
    3,
    17,
    16,
    18,
    4,
    5,
    19,
    20,
    0,
    6,
    15,
    21,
    8,
    31,
    10,
    24,
    7,
    11,
    23,
    22,
    25,
    38,
    12,
    26,
    27,
    32,
    13,
    28,
    30,
    34,
    33,
    36,
    35,
    48,
    62,
    50,
    66,
    40,
    45,
    60,
    39,
    42,
    14,
    54,
    70,
    29,
    55,
    71,
    41,
    69,
    57,
    73,
    51,
    67,
    37,
    65,
    43,
    44,
    49,
    64,
    78,
    80,
    96,
    58,
    46,
    94,
    47,
    52,
    61,
    75,
    77,
    92,
    63,
    91,
    68,
    56,
    81,
    111,
    59,
    72,
    88,
    86,
    100,
    74,
    85,
    115,
    53,
    101,
    116,
    87,
    129,
    90,
    93,
    109,
    84,
    132,
    82,
    83,
    108,
    123,
    76,
    79,
    124,
    110,
    95,
    102,
    117,
    105,
    120,
    99,
    131,
    97,
    125,
    112,
    113,
    89,
    104,
    103,
    114,
    119,
    98,
    130,
    118,
    106,
    121,
    134,
    122,
    133,
    135,
    137,
    136,
    151,
    165,
    126,
    150,
    180,
    138,
    142,
    158,
    127,
    157,
    149,
    128,
    143,
    148,
    141,
    140,
    164,
    179,
    156,
    171,
    159,
    175,
    145,
    144,
    146,
    155,
    153,
    170,
    185,
    154,
    186,
    168,
    169,
    201,
    178,
    152,
    184,
    183,
    162,
    194,
    147,
    166,
    160,
    182,
    196,
    198,
    214,
    163,
    174,
    188,
    192,
    177,
    220,
    206,
    208,
    167,
    176,
    224,
    212,
    203,
    219,
    222,
    211,
    218,
    173,
    181,
    161,
    213,
    187,
    204,
    207,
    202,
    200,
    172,
    197,
    193,
    216,
    217,
    209,
    215,
    223,
    191,
    189,
    210,
    190,
    195,
    199,
]


def test_omok_no_legal_draw_transcript(tmp_path):
    lane = "gomoku15_omok"
    op_moves = [0, 1, 2, 3]
    post = [4]
    hist = op_moves + post
    op = dict(moves=op_moves, next_player=1, opening_hash=identifier(lane, op_moves))
    sched = dict(
        stratum="X",
        round=0,
        lane=lane,
        opening_hash=op["opening_hash"],
        first_rc_p1=True,
        seed=33,
    )
    q = dict(
        cmd="move",
        game=lane,
        controller_mode="quartz_prod",
        budget_scope="request",
        budget_us=8000,
        hard_budget=True,
        require_evaluator=True,
        include_visit_probs=False,
        budget_reserve_us=1250,
    )
    a = dict(
        controller_mode="quartz_prod",
        clock="wall",
        evaluator_loaded=True,
        budget_scope="request",
        budget_us=8000,
        budget_reserve_us=1250,
        evaluator_sha256="eval",
        observer_sha256="obs",
    )

    def run_case(lane_name, next_legal_count, next_outcome_p1, winner, score):
        games, rows = [], []
        op_c = dict(
            moves=op_moves, next_player=1, opening_hash=identifier(lane_name, op_moves)
        )
        sched_c = dict(sched, lane=lane_name, opening_hash=op_c["opening_hash"])
        for sw in (0, 1):
            gid = f"g01_k3/X/0/{lane_name}/0/{sw}"
            rc = 1 if sw == 0 else -1
            games.append(
                dict(
                    game_id=gid,
                    round=0,
                    lane=lane_name,
                    pair=0,
                    swap=sw,
                    opening_hash=op_c["opening_hash"],
                    open_plies=4,
                    rc_player=rc,
                    rc_is_p1=sw == 0,
                    terminal=True,
                    cap_hit=False,
                    outcome_p1=winner,
                    score=score if sw == 0 else 1 - score,
                    moves=hist,
                    rc_moves=1 if sw == 0 else 0,
                    ref_moves=0 if sw == 0 else 1,
                    rc_bin_sha256="rc",
                    ref_bin_sha256="ref",
                    evaluator_sha256="eval",
                    observer_sha256="obs",
                )
            )
            side = "rc" if sw == 0 else "ref"
            seq = 1 + sw
            t = seq * 200_000_000
            rows.append(
                dict(
                    k=f"{gid}/0/{side}/{seq}",
                    s=side,
                    seq=seq,
                    r=0,
                    sw=sw,
                    l=lane_name,
                    ev="eval",
                    obs="obs",
                    binary=side,
                    t_send_mono_ns=t,
                    t_recv_mono_ns=t + 1_000_000,
                    rtt_ns=1_000_000,
                    request_wire=json.dumps(
                        dict(q, game=lane_name, moves=op_moves, seed=33)
                    ),
                    response_wire=json.dumps(
                        dict(
                            a,
                            chosen_idx=4,
                            next_is_terminal=False,
                            next_legal_count=next_legal_count,
                            next_outcome_p1=next_outcome_p1,
                            next_player=1,
                        )
                    ),
                )
            )
        (tmp_path / "schedule.jsonl").write_text(json.dumps(sched_c) + "\n")
        (tmp_path / "games.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in games)
        )
        with gzip.open(tmp_path / "moves.jsonl.gz", "wt") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        return list(
            transcripts(
                tmp_path,
                [(sched_c, op_c)],
                "X",
                3,
                {"rc": "rc", "ref": "ref"},
                "eval",
                {lane_name: "obs"},
                None,
                lambda *args: None,
            )
        )

    assert len(run_case("gomoku15_omok", 0, 0, 0, 0.5)) == 2
    with pytest.raises(ValueError, match="terminal reply"):
        run_case("gomoku15_omok", 0, 0, 1, 1.0)
    with pytest.raises(ValueError, match="terminal reply"):
        run_case("gomoku15_omok", 1, 0, 0, 0.5)
    with pytest.raises(ValueError, match="terminal reply"):
        run_case("gomoku7", 0, 0, 0, 0.5)


def test_optional_native_rules_probe():
    binary = os.getenv("QUARTZ_PROBE")
    if binary:
        with rules(Path(binary)) as replay:
            args = ("tictactoe", [0, 3, 1, 4, 2], [3, 1, 4, 2], 1, [-1, 1, -1, 1])
            replay(*args, 1)
            with pytest.raises(ValueError, match="forged terminal"):
                replay(*args, -1)
            omok_players = [1 if i % 2 == 0 else -1 for i in range(220)]
            replay(
                "gomoku15_omok",
                OMOK_224_NO_LEGAL_BLACK,
                OMOK_224_NO_LEGAL_BLACK[4:],
                4,
                omok_players,
                0,
            )
            with pytest.raises(ValueError, match="forged terminal"):
                replay(
                    "gomoku15_omok",
                    OMOK_224_NO_LEGAL_BLACK,
                    OMOK_224_NO_LEGAL_BLACK[4:],
                    4,
                    omok_players,
                    1,
                )


def test_faulty_low_fixture_does_not_reach_workers(tmp_path, monkeypatch):
    from tools.v13 import g01_joint_p8 as g

    monkeypatch.setattr(g, "RAW", tmp_path)
    monkeypatch.setattr(g, "_wait_for_external_heavy_jobs", lambda *_: None)
    monkeypatch.setattr(
        g,
        "check_low_load_idle",
        lambda *_: dict(
            mean_cpu_util_pct=18.4, mean_gpu_util_pct=0.0, ok=True, seconds=60
        ),
    )
    monkeypatch.setattr(
        g, "SubprocessMultiLaneWorkerV13", lambda *a, **kw: pytest.fail("GPU invoked")
    )
    (tmp_path / "G01_k404").mkdir()
    args = (
        "Combo171_low",
        tmp_path,
        "low",
        dict(B_per_stratum=3, confirmation_k=404, M_per_1round_block={}),
        {},
        tmp_path,
        tmp_path,
    )
    with pytest.raises(ValueError, match="mean_cpu"):
        g.run_stratum(*args)
    idle = tmp_path / "G01_k404" / "Combo171_low" / "idle.json"
    assert json.loads(idle.read_bytes())["mean_cpu_util_pct"] == 18.4
    with pytest.raises(FileExistsError):
        g.run_stratum(*args)
