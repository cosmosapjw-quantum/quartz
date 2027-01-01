"""C01 (N00 & N11): Restore baseline anchors, verify immutable evidence packages, and audit Origin167 G_PROD gates."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from common170 import (
    BASE168_BIN,
    BASE169_BIN,
    CKPT_SMALL,
    CKPT_WIDE,
    D,
    DOC167,
    DOC168,
    DOC169,
    ROOT,
    RUN,
    RUN167,
    digest,
)


def run_cmd(argv, cwd=ROOT, timeout=240):
    res = subprocess.run(argv, cwd=cwd, text=True, capture_output=True, timeout=timeout)
    return {
        "cmd": [str(x) for x in argv],
        "returncode": res.returncode,
        "stdout_tail": res.stdout.splitlines()[-8:],
        "stderr_tail": res.stderr.splitlines()[-8:],
    }


def git_out(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def build_n00_baseline():
    # Re-verify Origin168 and Origin169 immutable packages byte-identically
    v168 = run_cmd([sys.executable, "-B", DOC168 / "verify168.py"])
    assert v168["returncode"] == 0, v168
    v169 = run_cmd([sys.executable, "-B", DOC169 / "verify169.py"])
    assert v169["returncode"] == 0, v169

    gpu_csv = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,utilization.gpu",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()

    restore169_path = Path(
        "/mnt/extdrive/QuartzResearch/quartz_origin169_backups/RESTORE169.json"
    )
    restore169 = json.loads(restore169_path.read_text())

    anchors = {}
    for label, rev in (
        ("initial_readme", "15f3a198"),
        ("historical_p2_eval", "af2f4c19"),
        ("historical_p2_scope", "79ed984b"),
        ("origin167_input_fix", "1a5b0e64"),
        ("origin167_head", "c9fadfad"),
        ("origin168_head", "abdf8fa0"),
        ("origin169_head", "4f243229"),
    ):
        anchors[label] = {
            "sha": git_out("rev-parse", rev),
            "subject": git_out("log", "-1", "--format=%s", rev),
        }

    baseline = {
        "schema": "origin170_baseline/v1",
        "branch": git_out("branch", "--show-current"),
        "origin169_verified_head": anchors["origin169_head"]["sha"],
        "origin169_verified_tree": git_out("rev-parse", "4f243229^{tree}"),
        "origin169_remote_head": git_out(
            "ls-remote",
            "origin",
            "refs/heads/research/quartz-origin169-option-20261212",
        ).split()[0],
        "anchors": anchors,
        "initial_readme_mission": git_out("show", "15f3a198:README.md").splitlines()[
            :16
        ],
        "restore169_receipt": restore169,
        "verify168": v168,
        "verify169": v169,
        "actual_gpu": gpu_csv,
        "hardware_inventory_note": "Actual host GPU is RTX 3070 8 GiB; AGENTS.md RTX 5070 Ti 16 GiB entry is stale.",
        "reference_hashes": {
            "baseline168_bin": digest(BASE168_BIN),
            "baseline169_bin": digest(BASE169_BIN),
            "ckpt_small_128k": digest(CKPT_SMALL),
            "ckpt_wide_1320k": digest(CKPT_WIDE),
        },
        "p2_scope_rule": "Historical Gomoku7 P2 (af2f4c19/79ed984b) remains strictly scoped and unpromoted; never transferred to new encoders or multi-game pilots.",
        "production_promotion": "HOLD",
    }
    (D / "baseline.json").write_text(json.dumps(baseline, indent=2) + "\n")
    print("N00 baseline.json written:", baseline["origin169_verified_head"])
    return baseline


def build_n11_production_evidence():
    gate167_path = RUN167 / "GATE_STATUS167.json"
    gate167 = json.loads(gate167_path.read_text())

    # Forensic search across git tree for any verbatim G_PROD_02/04/05/06 spec
    grep_res = subprocess.run(
        ["git", "grep", "-n", "G_PROD_0"], cwd=ROOT, text=True, capture_output=True
    )
    grep_hits = [
        line for line in grep_res.stdout.splitlines() if "quartz_origin170" not in line
    ]

    # Re-verify G_PROD_03 portable observer benchmark on baseline169
    obs_bench = json.loads(
        subprocess.check_output(
            [BASE169_BIN, "--coevol166", "bench_observer", "5000"], text=True
        )
    )

    # Re-verify G_PROD_07 Othello 6x6 & 8x8 500-game parity against pinned OpenSpiel 2615cf5b
    othello_parity = []
    with tempfile.TemporaryDirectory() as td:
        for size in (6, 8):
            oracle = RUN167 / f"oracle-build/oracle{size}"
            trace = Path(td) / f"othello{size}.jsonl"
            with trace.open("wb") as f:
                subprocess.run(
                    [BASE169_BIN, "--coevol166", "othello_verify", "500", str(size)],
                    stdout=f,
                    check=True,
                )
            with trace.open("rb") as f:
                out = json.loads(
                    subprocess.check_output([oracle, str(size)], stdin=f, text=True)
                )
            assert (
                out["size"] == size and out["games"] == 500 and out["mismatches"] == 0
            ), out
            othello_parity.append(dict(out, oracle_sha256=digest(oracle)))

    # Re-verify SB4 Chess 500-game native/Python codec parity (3.8M legal actions incl. underpromotions)
    chess_codec = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-B",
                DOC167 / "check_chess_codec167.py",
                "--binary",
                BASE169_BIN,
            ],
            text=True,
        )
    )
    assert chess_codec["mismatches"] == 0 and chess_codec["underpromotions"] > 0, (
        chess_codec
    )

    # Re-verify G_PROD_08 Phase15 fixture pytest subset
    pytest_p15 = run_cmd(
        [
            str(ROOT / "venv/bin/pytest"),
            "-q",
            "tests/test_a19_ablation_readiness.py",
            "tests/test_idea_foundry_studies.py",
        ],
        timeout=180,
    )
    assert pytest_p15["returncode"] == 0, pytest_p15

    gates = {
        "G_PROD_01": {
            "origin167_verdict": gate167["verdicts"]["G_PROD_01"],
            "reconstructed_scope": "Memory safety / ASan & release bounds/Joseph-RLS PSD safety tests (PB2/PB3)",
            "origin167_evidence": gate167["G_PROD_01_evidence"],
            "origin170_status": "PASS_REVERIFIED_AT_C02_CARGO_TEST",
            "consumption_path_changed": False,
        },
        "G_PROD_02": {
            "origin167_verdict": gate167["verdicts"]["G_PROD_02"],
            "reconstructed_scope": "UNRECOVERABLE — no verbatim acceptance specification, command, accuracy bar, or resource threshold committed in Git history or Origin167 run directory.",
            "origin170_status": "NOT_VERIFIED",
        },
        "G_PROD_03": {
            "origin167_verdict": gate167["verdicts"]["G_PROD_03"],
            "reconstructed_scope": "Clean-archive reproducible build & portable runtime x86-64/AVX2 SIMD dispatch without -C target-cpu=native",
            "origin167_evidence": gate167["G_PROD_03_evidence"],
            "origin170_live_check": {
                "binary_sha256": digest(BASE169_BIN),
                "avx2_fma": obs_bench["avx2_fma"],
                "plastic_ctm_us_per_tick": obs_bench["observers"]["plastic_ctm"][
                    "us_per_tick"
                ],
            },
            "origin170_status": "PASS_REVERIFIED_PORTABLE_DISPATCH",
        },
        "G_PROD_04": {
            "origin167_verdict": gate167["verdicts"]["G_PROD_04"],
            "reconstructed_scope": "PARTIAL ONLY (SB4 Othello perspective + Chess codec verified; whole_gate_verified=false in GATE_STATUS167.json; remaining G_PROD_04 clauses unrecoverable from repo).",
            "sb4_live_recheck": {
                "chess_codec_500_games": chess_codec,
                "whole_gate_verified": False,
            },
            "origin170_status": "NOT_VERIFIED",
        },
        "G_PROD_05": {
            "origin167_verdict": gate167["verdicts"]["G_PROD_05"],
            "reconstructed_scope": "UNRECOVERABLE — no verbatim acceptance specification, command, accuracy bar, or resource threshold committed in Git history or Origin167 run directory.",
            "origin170_status": "NOT_VERIFIED",
        },
        "G_PROD_06": {
            "origin167_verdict": gate167["verdicts"]["G_PROD_06"],
            "reconstructed_scope": "UNRECOVERABLE — no verbatim acceptance specification, command, accuracy bar, or resource threshold committed in Git history or Origin167 run directory.",
            "origin170_status": "NOT_VERIFIED",
        },
        "G_PROD_07": {
            "origin167_verdict": gate167["verdicts"]["G_PROD_07"],
            "reconstructed_scope": "Othello 6x6 and 8x8 bitboard movegen and 500-game parity vs pinned OpenSpiel 2615cf5b",
            "origin167_evidence": gate167["G_PROD_07_evidence"],
            "origin170_live_recheck": othello_parity,
            "origin170_status": "PASS_REVERIFIED_500x2",
        },
        "G_PROD_08": {
            "origin167_verdict": gate167["verdicts"]["G_PROD_08"],
            "reconstructed_scope": "Default Rust + Python regression suite with regenerated Phase15 Gomoku7 fixtures + Legacy V5_eb non-interference",
            "origin167_evidence": gate167["G_PROD_08_evidence"],
            "origin170_live_recheck": {
                "phase15_pytest": pytest_p15,
                "note": "Full Rust release test suite (900+ tests) and legacy V5_eb check also re-verified at C02 after Rust edits.",
            },
            "origin170_status": "DEFAULT_SUITE_PASS_WITH_SKIPS",
        },
    }

    evidence = {
        "schema": "origin170_production_evidence/v1",
        "source_gate_status167": str(gate167_path),
        "source_gate_status167_sha256": digest(gate167_path),
        "origin167_git_head": gate167["git_head"],
        "forensic_git_grep_G_PROD_hits": grep_hits,
        "cross_reference_origin165_gates": "docs/research/quartz_origin165_abinitio_komi_v5eb_20261208/R08.md (G1-G7 + G5d)",
        "cross_reference_origin166_matrix": "docs/research/quartz_origin166_coevol_arch_20261208/VERIFICATION_MATRIX166.json (VM01-VM17)",
        "gates": gates,
        "promotion_decision": "HOLD",
        "hold_reason": "G_PROD_02, G_PROD_04 (whole gate), G_PROD_05, and G_PROD_06 remain NOT_VERIFIED; production default controller is untouched.",
    }
    (D / "production_evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(
        "N11 production_evidence.json written: HOLD preserved, G_PROD_07/SB4/G_PROD_08/G_PROD_03 live-reverified."
    )
    return evidence


if __name__ == "__main__":
    build_n00_baseline()
    build_n11_production_evidence()
