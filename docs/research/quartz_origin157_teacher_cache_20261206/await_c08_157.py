"""Wait read-only for verified C07, then admit/run C08 without publishing it.

Polls only the backup publication ledger and the C07 outer-process identity.
Waiting/control logs live outside RUN, so the C07 raw backup stays stable.
"""

from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

import common157 as c


def publications():
    path = c.BACKUP / "PUBLICATION157.jsonl"
    raw = path.read_text() if path.exists() else ""
    lines = raw.splitlines()
    if raw and not raw.endswith("\n"):
        lines = lines[:-1]  # an append still in progress is not a publication
    return [json.loads(line) for line in lines]


def process_identity(pid):
    path = Path("/proc") / str(pid) / "stat"
    if not path.exists():
        return None
    try:
        fields = path.read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return None if fields[0] == "Z" else fields[19]


def git_read(*args):
    proc = subprocess.run(
        ["git", *args],
        cwd=c.ROOT,
        text=True,
        capture_output=True,
        timeout=30,
        check=True,
    )
    return proc.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c07-outer-pid", type=int, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    args = parser.parse_args()
    if not 1 <= args.timeout_seconds <= 3600:
        raise ValueError("bounded timeout must be in [1,3600] seconds")
    control = c.ROOT.parent / "quartz_origin157_c08_control_20261206"
    control.mkdir(exist_ok=True)
    name = str(time.time_ns())
    receipt_path = control / ("AUTO_C08_" + name + ".json")
    start = time.monotonic()
    began = datetime.datetime.now(datetime.timezone.utc).isoformat()
    outer_identity = process_identity(args.c07_outer_pid)
    receipt = {
        "schema": "origin157_conditional_c08_execution/v1",
        "producer_sha256": c.sha(__file__),
        "began_utc": began,
        "c07_outer_pid": args.c07_outer_pid,
        "c07_outer_start_ticks": outer_identity,
        "timeout_seconds": args.timeout_seconds,
        "poll_seconds": 5,
        "publication_ledger": str(c.BACKUP / "PUBLICATION157.jsonl"),
        "logs_outside_raw_run": True,
        "c08_published_by_this_wrapper": False,
        "steps": [],
    }
    print(
        json.dumps(
            {"status": "waiting_read_only_for_C07", "receipt": str(receipt_path)}
        ),
        flush=True,
    )
    try:
        while True:
            rows = publications()
            matches = [row for row in rows if row["stage"] == "C07"]
            if matches:
                if len(matches) != 1 or rows[-1]["stage"] != "C07":
                    raise RuntimeError(
                        "C07 is duplicated or a later publication already exists"
                    )
                publication = matches[0]
                if publication["remote_verified"] != publication["head"]:
                    raise RuntimeError(
                        "C07 publication lacks equal remote_verified/head identity"
                    )
                # HEAD/network reads deliberately occur only after C07 appears.
                head = git_read("rev-parse", "HEAD")
                remote = git_read(
                    "ls-remote", "origin", "refs/heads/" + c.BRANCH
                ).split()[0]
                if head != publication["head"] or remote != head:
                    raise RuntimeError(
                        "current local/remote HEAD differs from verified C07"
                    )
                receipt["verified_C07"] = publication
                receipt["local_and_remote_head_rechecked"] = head
                break
            alive = process_identity(args.c07_outer_pid)
            if outer_identity is None or alive != outer_identity:
                # Close the final-publication/outer-exit race before failing.
                if any(row["stage"] == "C07" for row in publications()):
                    continue
                raise RuntimeError(
                    "C07 outer process ended without a C07 publication; preserved failure, no C08 mutation"
                )
            if time.monotonic() - start >= args.timeout_seconds:
                raise TimeoutError(
                    "C07 publication wait timed out; parent left untouched, no C08 mutation"
                )
            time.sleep(5)
        receipt["precondition_wait_wall_seconds"] = time.monotonic() - start
        commands = [
            [
                str(c.ROOT / "venv/bin/python"),
                str(c.D / "begin_stage157.py"),
                "C08",
                "mutate actual consumers and update evidence weights",
            ],
            [
                str(c.ROOT / "venv/bin/python"),
                str(c.D / "launch157.py"),
                "harness",
                "--stage",
                "C08",
            ],
        ]
        for number, command in enumerate(commands, 1):
            log = control / (name + f"-step{number}.log")
            before = time.monotonic()
            with log.open("x") as output:
                proc = subprocess.run(
                    command,
                    cwd=c.ROOT,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                )
            step = {
                "command": command,
                "exit_code": proc.returncode,
                "wall_seconds": time.monotonic() - before,
                "log": str(log),
                "log_sha256": c.sha(log),
            }
            receipt["steps"].append(step)
            print(json.dumps({"step": number, **step}), flush=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"C08 command {number} failed; pending state and raw failure logs retained"
                )
        harness = c.read(c.D / "MATHHARNESS157.json")
        update = c.read(c.D / "HARNESS_UPDATE157_C08.json")
        if (
            len(harness["candidates"]) != 18
            or update["stage"] != "C08"
            or update["status"] != "completed"
        ):
            raise RuntimeError("C08 materialization receipt/count failed validation")
        receipt["status"] = "C08_pending_review_actual_update_completed"
        receipt["harness_update"] = {
            "path": str(c.D / "HARNESS_UPDATE157_C08.json"),
            "sha256": c.sha(c.D / "HARNESS_UPDATE157_C08.json"),
            "current_candidates": update["current_candidates"],
            "unique_events": update["unique_events"],
            "pending_deferred_event_ids": update["pending_deferred_event_ids"],
        }
    except BaseException as error:
        receipt["status"] = "failed_without_C08_publication"
        receipt["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
        raise
    finally:
        receipt["ended_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        c.write(receipt_path, receipt)
        print(
            json.dumps({"status": receipt["status"], "receipt": str(receipt_path)}),
            flush=True,
        )


if __name__ == "__main__":
    main()
