from common import *
import concurrent.futures as cf


def one(lane):
    cmd = [str(PY), "-u", str(D / "generic_stateful_bench.py"), "--run", "--lane", lane]
    log = RUN / ("STATEFUL_" + lane + ".log")
    t = time.monotonic()
    with log.open("x") as f:
        try:
            p = subprocess.run(
                cmd,
                cwd=ROOT,
                env=env(),
                stdout=f,
                stderr=subprocess.STDOUT,
                timeout=600,
            )
            rc = p.returncode
            status = "COMPLETED" if rc == 0 else "FAILED"
        except subprocess.TimeoutExpired:
            rc = None
            status = "TIMEOUT"
    out = dict(
        lane=lane,
        argv=cmd,
        exit=rc,
        status=status,
        seconds=time.monotonic() - t,
        log=str(log.relative_to(RUN)),
        log_sha=sha(log),
    )
    write(RUN / ("STATEFUL_" + lane + "_PROCESS_RESULT.json"), out)
    print("STATEFUL", lane, status, round(out["seconds"], 2), flush=True)
    return out


def main():
    verify_inputs()
    cmd = [str(PY), "-u", str(D / "generic_stateful_bench.py"), "--validate"]
    with (RUN / "STATEFUL_VALIDATE.log").open("x") as f:
        p = subprocess.run(
            cmd, cwd=ROOT, env=env(), stdout=f, stderr=subprocess.STDOUT, timeout=120
        )
    write(
        RUN / "STATEFUL_VALIDATE_PROCESS_RESULT.json",
        dict(argv=cmd, exit=p.returncode, log_sha=sha(RUN / "STATEFUL_VALIDATE.log")),
    )
    assert p.returncode == 0
    lanes = list(read(D / "GENERIC_STATEFUL_PLAN.json")["lanes"])
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(one, lanes))
    write(
        D / "STATEFUL_EXECUTION.json",
        dict(
            results=results,
            scope="same fixed144 generic cells, existing state-session transport; all meta23 subset includingGomoku7; source algorithms and model weights unchanged.",
        ),
    )
    verify_inputs()


if __name__ == "__main__":
    main()
