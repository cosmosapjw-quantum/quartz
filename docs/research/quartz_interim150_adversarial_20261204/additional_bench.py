"""Dispatch fixed remaining benchmark cells; source algorithms remain frozen."""

from common import *
import concurrent.futures as cf


def run(job):
    name, cmd, limit = job
    log = RUN / (name + ".log")
    t = time.monotonic()
    with log.open("x") as f:
        try:
            r = subprocess.run(
                cmd,
                cwd=ROOT,
                env=env(),
                stdout=f,
                stderr=subprocess.STDOUT,
                timeout=limit,
            )
            status = "COMPLETED" if r.returncode == 0 else "FAILED"
            rc = r.returncode
        except subprocess.TimeoutExpired:
            status = "TIMEOUT"
            rc = None
    out = dict(
        name=name,
        argv=cmd,
        status=status,
        exit=rc,
        seconds=time.monotonic() - t,
        log=str(log.relative_to(RUN)),
        log_sha=sha(log),
    )
    write(RUN / (name + "_PROCESS_RESULT.json"), out)
    print("ADDITIONAL", name, status, round(out["seconds"], 2), flush=True)
    return out


def main():
    verify_inputs()
    ep = RUN / "external/PLAN.json"
    assert sha(ep) == read(D / "ADDITIONAL_FREEZE.json")["external_plan_sha"]
    jobs = [
        (
            "EXTERNAL",
            [
                str(PY),
                "-u",
                str(D / "external_bench.py"),
                "--run",
                "--plan-sha",
                sha(ep),
                "--workers",
                "3",
            ],
            2100,
        )
    ]
    for lane in read(D / "GENERIC_PLAN.json")["lanes"]:
        if lane != "tictactoe":
            jobs.append(
                (
                    "GENERIC_" + lane,
                    [
                        str(PY),
                        "-u",
                        str(D / "generic_bench.py"),
                        "--run",
                        "--lane",
                        lane,
                    ],
                    600,
                )
            )
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        r = list(ex.map(run, jobs))
    write(
        D / "ADDITIONAL_EXECUTION.json",
        dict(
            results=r,
            scope="Frozen 144 generic total including initial TTT8; frozen80 external, no roster changes after outcomes. Shared-host timing only.",
        ),
    )
    verify_inputs()


if __name__ == "__main__":
    main()
