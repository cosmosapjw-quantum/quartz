"""Resume the uncommitted C09 checkpoint after SVG-only whitespace repair."""

import json
import shutil
import subprocess

import close_stage155 as S


def main():
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=S.ROOT, text=True
        ).strip()
        == "d77350996bea6a0a225db2e0a00abef35f8d09c6"
    )
    assert [
        json.loads(x)["stage"]
        for x in (S.D / "STAGES155.jsonl").read_text().splitlines()
    ][-1] == "C08"
    assert S.read(S.OPS / "C09_CHECKPOINT_EXECUTION155.json")["exit_code"] == 1
    for backup in (S.HOT, S.EXTERNAL):
        assert (
            json.loads((backup / "PUBLICATION155.jsonl").read_text().splitlines()[-1])[
                "stage"
            ]
            == "C08"
        )
    assert (
        S.sha(S.D / "MATHHARNESS155.json")
        == "cad55cdf7026d13af0c5bf66305fde9be4f25968996bead08f06ffc2b8eccbc0"
    )
    assert S.read(S.D / "FIGURE_FORMAT155.json")["token_stream_unchanged"]
    checkpoint = S.phase(
        "C09",
        "CHECKPOINT_RETRY1",
        [
            str(S.PY),
            "-B",
            "-u",
            str(S.D / "hot_backup155.py"),
            "checkpoint",
            "C09",
            "independent raw review and witnessed finite contrasts",
            "--execute",
        ],
    )
    latest = json.loads(
        (S.EXTERNAL / "PUBLICATION155.jsonl").read_text().splitlines()[-1]
    )
    assert latest["stage"] == "C09"
    print("PUBLISHED155 " + json.dumps(latest), flush=True)
    helper = S.HOT / "restore_tools" / latest["head"][:12] / "restore155.py"
    restored = S.phase(
        "C09",
        "RESTORE",
        [
            str(S.PY),
            "-B",
            "-u",
            str(helper),
            "C09",
            "--backup-dir",
            str(S.HOT),
            "--scratch-dir",
            "/tmp",
        ],
    )
    readback = S.HOT / "READBACK-C09.json"
    result = S.read(readback)
    assert (
        result["status"] == "implementation_verified"
        and result["head"] == latest["head"]
    )
    compact = dict(
        stage="C09",
        head=result["head"],
        tree=result["tree"],
        readback_sha256=S.sha(readback),
        readback_source=str(readback),
        data_paths_restored=result["data_paths_restored"],
        cas_objects_checked=result["cas_objects_checked"],
        restore_elapsed_s=result["elapsed_s"],
        checkpoint_execution=checkpoint,
        restore_execution=restored,
        previous_failure="pre-commit SVG trailing whitespace; original bytes and failed attempt retained",
    )
    S.write(S.OPS / "CLOSURE-C09.json", compact)
    assert not (S.D / "READBACK-C09.json").exists()
    shutil.copyfile(readback, S.D / "READBACK-C09.json")
    assert S.sha(S.D / "READBACK-C09.json") == S.sha(readback)
    S.write(S.D / "C09_CLOSURE155.json", compact)
    print("RESTORED155 " + json.dumps(compact), flush=True)


if __name__ == "__main__":
    main()
