"""C01 (N01): Observation contract checks and concrete minimal counterexamples across all 9 lanes."""

import gzip
import json
import subprocess
import sys
import numpy as np
import torch

from common170 import BASE169_BIN, CKPT_WIDE, D, DOC167, FAMILY, PREV168, digest
from model168 import batch, decode_chess_action
from training169 import Reader, relative


class DeployWide(Reader):
    def forward(self, b):
        r = self.core(b)
        c = r["capsules"]
        r["value"] = self.core.val_head(
            torch.cat([c.mean(1) + self.delta(relative(c)), b["G"]], 1)
        ).squeeze(-1)
        return r


def find_othello_forced_pass_counterexample():
    """Find a concrete minimal Othello6 trajectory containing a forced pass (action 36)
    and demonstrate chronological ply != disc_count - 4 (refuting exp_f_learning167.py:21)."""
    out = subprocess.check_output(
        [BASE169_BIN, "--coevol166", "othello_verify", "40", "6"], text=True
    )
    for line in out.splitlines():
        row = json.loads(line)
        for ply, (mv, legal) in enumerate(zip(row["moves"], row["legal_trace"])):
            if mv == 36:
                discs_placed_before = sum(1 for a in row["moves"][:ply] if a != 36)
                naive_ply_after_pass = (
                    discs_placed_before  # sum(obs)-4 does not increment on pass
                )
                true_ply_after_pass = ply + 1
                return {
                    "lane": "othello6",
                    "game": row["game"],
                    "pass_at_ply": ply,
                    "legal_at_pass": legal,
                    "moves_prefix": row["moves"][: ply + 2],
                    "true_model_ply_after_pass": true_ply_after_pass,
                    "naive_disc_count_minus_4_after_pass": naive_ply_after_pass,
                    "ply_discrepancy": true_ply_after_pass - naive_ply_after_pass,
                    "note": "Rust Othello::model_ply169 increments on forced pass while exp_f_learning167.py:21 sum(obs)-4 stalls.",
                }
    raise RuntimeError("No forced pass found in 40 Othello6 games")


def chess_special_actions_witness():
    """Extract concrete underpromotion and special-action examples from 500 native Chess games."""
    rec = json.loads(
        subprocess.check_output(
            [BASE169_BIN, "--coevol166", "chess_codec_verify"], text=True
        )
    )
    under_examples = []
    castling_like = []
    for (side, action, src, dst, under), count in rec["tuples"]:
        f, t, kind, piece = decode_chess_action(action, side)
        assert (f, t, piece) == (src, dst, under)
        if under and len(under_examples) < 6:
            under_examples.append(
                dict(
                    player=side,
                    action=action,
                    src=src,
                    dst=dst,
                    underpromotion=under,
                    kind=kind,
                    count=count,
                )
            )
        if src in (4, 60) and abs(dst - src) == 2 and len(castling_like) < 4:
            castling_like.append(
                dict(
                    player=side, action=action, src=src, dst=dst, kind=kind, count=count
                )
            )
    assert under_examples and castling_like
    return {
        "lane": "chess",
        "games": rec["games"],
        "plies": rec["plies"],
        "unique_tuples": len(rec["tuples"]),
        "underpromotion_witnesses": under_examples,
        "castling_witnesses": castling_like,
    }


@torch.inference_mode()
def check_model_ply_and_legal_permutation_witnesses():
    """Demonstrate on the actual 1.32M wide checkpoint (CPU) that:
    1) Identical Go9 board at different ply (e.g., revisit / pass sequence) alters NN value & policy.
    2) Permuting legal move order permutes NN policy outputs identically while preserving value.
    """
    torch.set_num_threads(1)
    ckpt = torch.load(CKPT_WIDE, map_location="cpu", weights_only=True)
    net = DeployWide(True).cpu()
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()

    def run_cpu(items):
        b = batch(items)
        b_cpu = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in b.items()}
        out = net(b_cpu)
        val = out["value"].numpy()
        pol = out["logits"].softmax(1).numpy()
        return val, pol

    lane_contracts = {}
    for lane in FAMILY:
        with gzip.open(PREV168 / f"{lane}_test.jsonl.gz", "rt") as f:
            sample = json.loads(next(f))
        sample.pop("visit_probs", None)
        n_act = sample["n_actions"]
        legal = sample["legal"]
        assert legal and len(legal) == len(set(legal))
        assert all(0 <= a < n_act for a in legal)
        assert sample["player"] in (-1, 1)
        assert abs(float(sample.get("terminal_z", 0.0))) <= 1.0 + 1e-6

        # Test 1: Same board/planes/legal, different ply (transposition / pass revisit witness)
        s_ply2 = dict(sample, ply=sample["ply"] + 2)
        v, p = run_cpu([sample, s_ply2])
        ply_val_diff = float(abs(v[0] - v[1]))
        ply_pol_diff = float(np.max(np.abs(p[0, : len(legal)] - p[1, : len(legal)])))

        # Test 2: Reversed legal move order
        s_rev = dict(sample, legal=list(reversed(legal)))
        vr, pr = run_cpu([sample, s_rev])
        perm_val_diff = float(abs(vr[0] - vr[1]))
        perm_pol_diff = float(
            np.max(np.abs(pr[0, : len(legal)] - pr[1, : len(legal)][::-1]))
        )
        assert perm_val_diff <= 1e-5 and perm_pol_diff <= 1e-5, (
            lane,
            perm_val_diff,
            perm_pol_diff,
        )

        lane_contracts[lane] = {
            "family": FAMILY[lane],
            "n_actions": n_act,
            "planes_len": len(sample["planes"]),
            "sample_ply": sample["ply"],
            "sample_n_legal": len(legal),
            "same_board_plus2_ply_val_diff": ply_val_diff,
            "same_board_plus2_ply_pol_max_diff": ply_pol_diff,
            "legal_reversal_val_diff": perm_val_diff,
            "legal_reversal_aligned_pol_max_diff": perm_pol_diff,
        }
    return lane_contracts


def main():
    othello_ce = find_othello_forced_pass_counterexample()
    chess_ce = chess_special_actions_witness()
    lane_checks = check_model_ply_and_legal_permutation_witnesses()

    # Verify same-board different-ply produces strictly nonzero NN output shift on Go9/Chess/Omok15
    assert lane_checks["go9_cn"]["same_board_plus2_ply_val_diff"] > 0.0
    assert lane_checks["chess"]["same_board_plus2_ply_val_diff"] > 0.0
    assert lane_checks["gomoku15_omok"]["same_board_plus2_ply_val_diff"] > 0.0

    contracts = {
        "schema": "origin170_contracts/v1",
        "binary_sha256": digest(BASE169_BIN),
        "checkpoint_sha256": digest(CKPT_WIDE),
        "root_utility_bounds": [-1.0, 1.0],
        "termination_categories": [
            "natural_terminal",
            "natural_draw",
            "ply_cap_censored",
            "execution_error",
        ],
        "cache_key_required_fields": [
            "lane_id",
            "encoder_rev",
            "weights_digest",
            "player",
            "ply_u16",
            "num_actions",
            "planes_ieee754_f32_le",
            "legal_moves_exact_order",
            "tt_hash",
        ],
        "lanes": lane_checks,
        "counterexamples": {
            "othello_forced_pass_ply_divergence": othello_ce,
            "chess_special_actions_codec": chess_ce,
            "go9_same_board_diff_ply_output_shift": {
                "lane": "go9_cn",
                "val_diff_at_ply_plus_2": lane_checks["go9_cn"][
                    "same_board_plus2_ply_val_diff"
                ],
                "pol_diff_at_ply_plus_2": lane_checks["go9_cn"][
                    "same_board_plus2_ply_pol_max_diff"
                ],
                "implication": "Cache keys omitting ply alias distinct neural network outputs on Go9/Chess/Othello revisits or post-pass transpositions.",
            },
        },
        "isolated_failures": [],
        "omission_rate": 0.0,
    }
    (D / "contracts.json").write_text(json.dumps(contracts, indent=2) + "\n")
    print(
        "N01 contracts.json written:",
        "go9_ply_val_diff=",
        round(lane_checks["go9_cn"]["same_board_plus2_ply_val_diff"], 7),
        "othello_pass_ply_gap=",
        othello_ce["ply_discrepancy"],
    )


if __name__ == "__main__":
    main()
