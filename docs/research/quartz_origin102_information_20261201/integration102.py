"""One scoped integration run on the production sources used by Origin102."""
from paths102 import *
import subprocess
import time

def main():
    assert read(RUN/"STATE102.json")["stage"] == "C07"
    for name in ("NN_LOCK102.json","RAPFILOCK102.json","MULTILOCK102.json"):
        assert (D/name).is_file()
    built = read(D/"BINARY102.json")
    for p,h in built["source"].items():
        assert sha(ROOT/p) == h
    for p,h in built["binaries"].items():
        assert sha(p) == h
    checks = []
    for binary in ("mcts_demo","quartz_multigame_decomp"):
        cmd = ["cargo","test","--release","--locked","-j1","--bin",binary,"--","--test-threads=1"]
        log = RUN/f"INTEGRATION_{binary}102.log"
        assert not log.exists(), "Do not overwrite an integration attempt."
        t = time.time()
        with log.open("w") as out:
            p = subprocess.run(cmd,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
        lines = log.read_text(errors="replace").splitlines()
        summary = [line for line in lines if line.startswith("test result:")]
        row = dict(command=cmd,exit_code=p.returncode,seconds=time.time()-t,
                   log=str(log),log_sha256=sha(log),test_summary=summary)
        checks.append(row)
        write(D/"INTEGRATION102.json",dict(source=sha(__file__),checks=checks,
             status="implementation-verified-scoped" if all(c["exit_code"]==0 for c in checks) else "failed",
             binary_source=sha(D/"BINARY102.json"),scope="Two affected native binaries, full Rust tests. Whole-repo Ruff gate not asserted."))
        print("INTEGRATION102",binary,p.returncode,summary,flush=True)
        if p.returncode:
            raise SystemExit(p.returncode)
    for p,h in built["binaries"].items():
        assert sha(p) == h

if __name__ == "__main__":
    main()
