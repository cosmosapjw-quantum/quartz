#!/usr/bin/env python3
"""Serialize the four remaining original checkpoint/mirror transactions.

No retry, stage skip, source-pin change or storage fallback is performed here.
A failed admission/checkpoint is preserved for an explicit state diagnosis.
"""

from contextlib import redirect_stdout, redirect_stderr
import json
from pathlib import Path
import shutil
import sys
import time

from common156 import D, ROOT, RUN, read, write, sha
from stage156 import stage
import hot_backup156 as H


STAGES = [
    (
        "C07",
        "two-factor complete-cost Shapley attribution reserve",
        "phi_model=((C00-C10)+(C01-C11))/2 and phi_gate=((C00-C01)+(C10-C11))/2 sum exactly to C00-C11; measured factorial attribution is descriptive, not a pure causal mechanism.",
        ["N155-C10", "N155-C01"],
    ),
    (
        "C08",
        "conditional two-mode Hankel realization reserve",
        "For h_k=a*lambda1^k+b*lambda2^k, detH0=a*b*(lambda1-lambda2)^2; nonzero determinant requires at least two states only within the declared scalar LTI realization class.",
        ["N155-R09", "N155-R04"],
    ),
    (
        "C09",
        "ordered affine trace composition reserve",
        "Known exogenous affine updates compose associatively as (a2*a1,a2*b1+b2); exact ordered block replay does not establish float32 bit identity or parallelize endogenous feedback.",
        ["N155-R09", "N155-R03"],
    ),
    (
        "C10",
        "constructive finite convex support reduction reserve",
        "Affine-null weight elimination preserves total mass and first moments with support at most d+1; it does not preserve nonlinear values, rule/history identity or exact search payloads.",
        ["N155-R10", "N155-R02"],
    ),
]


def preserve_previous(ops, previous):
    receipt = ops / f"{previous}_CHECKPOINT_DISPATCH.json"
    assert read(receipt)["exit_code"] == 0
    destination = RUN / "verification156/checkpoint_dispatch"
    destination.mkdir(parents=True, exist_ok=True)
    for source in (receipt, ops / f"{previous}_CHECKPOINT.log"):
        digest = sha(source)
        target = destination / source.name
        if target.exists():
            assert sha(target) == digest, (
                "previous immutable checkpoint evidence changed"
            )
        else:
            shutil.copy2(source, target)
        assert sha(target) == digest


def main():
    if not __debug__:
        raise RuntimeError("validation requires assertions enabled")
    assert len(sys.argv) == 1, (
        "this runner starts once at C07; diagnose failures explicitly"
    )
    for name in (
        "C07.md",
        "C08.md",
        "C09.md",
        "C10.md",
        "REPORT156.md",
        "NEXT157_SPEC.md",
        "SCIENTIFIC_REVIEW156.md",
        "SCIENTIFIC_CHECKS156.json",
        "DEPLOYMENT_ACTUAL156.json",
        "finalize_research156.py",
    ):
        assert (D / name).is_file(), name
    deployment = read(D / "DEPLOYMENT_ACTUAL156.json")
    assert (
        deployment["status"] == "implementation_verified"
        and deployment["completed_probes"] == 46
    )
    assert H.load_state()["last_external_stage"] == "C06"
    ops = ROOT.parent / "quartz_origin156_operations_20261205"
    previous = "C06"
    for label, title, definition, lineage in STAGES:
        assert H.load_state()["last_external_stage"] == previous
        preserve_previous(ops, previous)
        path = ops / f"{label}_CHECKPOINT.log"
        receipt_path = ops / f"{label}_CHECKPOINT_DISPATCH.json"
        assert not path.exists() and not receipt_path.exists(), (
            "preserve existing stage attempt"
        )
        callback = None
        if label == "C10":
            from finalize_research156 import close

            callback = close
        print(json.dumps({"phase": "started", "stage": label}), flush=True)
        started = time.monotonic()
        try:
            with (
                path.open("x") as stream,
                redirect_stdout(stream),
                redirect_stderr(stream),
            ):
                result = stage(
                    label,
                    title,
                    definition,
                    lineage,
                    status="numerically_checked_reserve",
                    before_checkpoint=callback,
                )
            value = dict(
                exit_code=0,
                elapsed_wall_s=time.monotonic() - started,
                publication=result,
                runner_sha256=sha(__file__),
                log_sha256=sha(path),
            )
        except BaseException as error:
            write(
                receipt_path,
                dict(
                    exit_code=1,
                    elapsed_wall_s=time.monotonic() - started,
                    error=repr(error),
                    runner_sha256=sha(__file__),
                    log_sha256=sha(path) if path.exists() else None,
                    automatic_retry=False,
                ),
            )
            raise
        write(receipt_path, value)
        print(
            json.dumps(
                {
                    "phase": "published_and_mirrored",
                    "stage": label,
                    "head": result["head"],
                    "elapsed_wall_s": value["elapsed_wall_s"],
                }
            ),
            flush=True,
        )
        previous = label


if __name__ == "__main__":
    main()
