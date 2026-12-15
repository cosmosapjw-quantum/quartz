#!/usr/bin/env python3
"""N00 inventory for the QUARTZ v1.2 convergence run: git state, artifact digests, tools, devices,
external drive and active work. Home-directory paths are written as "~/..." (public evidence branch)."""
import hashlib
import json
import os
import platform
import subprocess as sp
import sys
import time
from pathlib import Path

HOME = str(Path.home())
Q = Path(HOME) / "quantum/research"
S = Q / "quartz_v12_convergence_20261215"
R = Q / "quartz_v110_release_20261215_run"
REL = Q / "quartz_v110_release_20261215"
PLAN = "bfefd9b18ab38f29e7b63efd72fa74670fe7dd95"
FROZEN = "aa2e1332ad672907ab765244f3516be2a561b5a1"
V110 = "d62739947d4f12ec414b863e4608133bcf973ce9"
RESEARCH = "a1fdf4e1ae14b0d5ca2b98494e234b5e427907a4"
C14R = "574ea5609386ee738832580b3cb0be3c6c4102de"


def clean(s):
    return s.replace(HOME, "~") if isinstance(s, str) else s


def run(cmd, cwd=None):
    p = sp.run(cmd, cwd=cwd, shell=isinstance(cmd, str), capture_output=True, text=True)
    return {"rc": p.returncode, "out": clean(p.stdout.strip()), "err": clean(p.stderr.strip()[-400:])}


def out(cmd, cwd=None):
    return run(cmd, cwd)["out"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a, cwd=S):
    return out(["git", *a], cwd=cwd)


inv = {"schema": "quartz_v12conv_inventory/1", "node": "N00", "attempt": 1,
       "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

plan_files = git("ls-tree", "-r", "--name-only", PLAN, "docs/superpowers/plans/quartz-v1.2-20261215/").split()
inv["plan"] = {
    "ref": "refs/heads/plan/quartz-v1.2-production-20261215", "pinned_sha": PLAN,
    "remote_sha": git("ls-remote", "origin", "refs/heads/plan/quartz-v1.2-production-20261215").split()[0],
    "parent": git("rev-parse", PLAN + "^"),
    "diff_vs_parent": git("diff", "--name-status", PLAN + "^", PLAN).splitlines(),
    "files_sha256": {f.rsplit("/", 1)[1]: hashlib.sha256(
        sp.run(["git", "show", f"{PLAN}:{f}"], cwd=S, capture_output=True).stdout).hexdigest() for f in plan_files},
}
tags = {}
for t in ("v1.0.0-quartz-origin173", "v1.0.1-quartz-origin174", "v1.1.0"):
    lines = git("ls-remote", "origin", f"refs/tags/{t}", f"refs/tags/{t}^{{}}").splitlines()
    d = {ln.split()[1]: ln.split()[0] for ln in lines}
    tags[t] = {"tag_object": d.get(f"refs/tags/{t}"), "peeled": d.get(f"refs/tags/{t}^{{}}")}
branches = {}
for b in ("release/quartz-v1.1.0-production-20261215", "plan/quartz-v1.2-production-20261215",
          "evidence/quartz-origin174-production", "main", "research/quartz-v1.2-convergence-20261215",
          "evidence/quartz-v1.2-convergence-20261215", "research/quartz-v1.2-opt-20261215"):
    ln = git("ls-remote", "origin", f"refs/heads/{b}")
    branches[b] = ln.split()[0] if ln else None
inv["git"] = {
    "origin": git("remote", "get-url", "origin"),
    "research_head": git("rev-parse", "research/quartz-v1.2-opt-20261215"),
    "research_head_expected": RESEARCH, "c14r": git("rev-parse", C14R + "^{commit}"),
    "c14r_subject": git("log", "-1", "--format=%s", C14R),
    "s_branch": git("branch", "--show-current"), "s_head": git("rev-parse", "HEAD"),
    "s_sparse_paths": len(git("sparse-checkout", "list").split()),
    "worktrees": [clean(x) for x in git("worktree", "list").splitlines()],
    "remote_tags": tags, "remote_branches": branches,
}
inv["games_diff"] = {
    "frozen_base": FROZEN,
    "frozen_vs_v1.1.0": git("diff", "--name-only", FROZEN, V110, "--", "src/games").split(),
    "frozen_vs_research_a1fdf4e1": git("diff", "--name-only", FROZEN, RESEARCH, "--", "src/games").split(),
    "v1.1.0_vs_research_a1fdf4e1": git("diff", "--name-only", V110, RESEARCH, "--", "src/games").split(),
    "frozen_vs_S_head": git("diff", "--name-only", FROZEN, "HEAD", "--", "src/games").split(),
    "S_untracked_or_modified_games": git("status", "--porcelain", "--untracked-files=all", "--", "src/games").split(),
    "research_commits_touching_games": git("log", "--format=%h %s", f"{V110}..{RESEARCH}", "--", "src/games").splitlines(),
}


def art(path, expected=None):
    p = Path(path)
    if not p.exists():
        return {"path": clean(str(p)), "present": False}
    d = {"path": clean(str(p)), "present": True, "bytes": p.stat().st_size, "sha256": sha(p)}
    if expected:
        d["expected"] = expected
        d["match"] = d["sha256"] == expected
    return d


inv["binaries"] = {
    "v1.1.0_release": art(R / "bins/mcts_demo_v110_rc_final", "e02c77368e3260c054d512059ca977eff39a137b48fe51d11246dd5a2ee6d819"),
    "c14r_research": art(R / "v12/bins/mcts_demo_574ea560_c14r", "c03737a43f5eedb11627f3f67da228f47ae1c22d80e14334ba08c25e5be98385"),
    "v1.1.0_published_tarball": art(R / "release/quartz-release.tar.gz", "bbbc8d3c23bef178aec38dd8262fcf4f50d92cb1f6d4ec6f53caafc012397166"),
}
inv["models"] = {p.name: art(p) for p in sorted((R / "assets/models").glob("*.pt"))}
for name, exp in (("fit171_p0_s1711_alloc_spread.pt", "724cf08dcf13ce46f82d36a75081f225ddf9faf59beb7895fc00eb444418e1a8"),
                  ("fit174_gen2_s1941_mean.pt", "a49e83e230a6ebec3e85d2c171d752e7c7a3494ef24243d0ffafdd2a1c42c7ca")):
    if name in inv["models"]:
        inv["models"][name]["expected"] = exp
        inv["models"][name]["match"] = inv["models"][name]["sha256"] == exp
inv["observers"] = {p.name: art(p) for p in sorted((R / "assets/observers").glob("*.bin"))}
spec = S / "docs/production/PRODUCTION_GATES_SPEC.json"
sj = json.loads(spec.read_text())
inv["spec"] = {"sha256": sha(spec), "expected": "88612c878d3d11f7b50158332003e182288c03f59bce2c62cfd8216242f73d9c",
               "gates": sorted(sj["gates"].keys()), "invariants": sj["invariants"],
               "clauses": sum(len(x["clauses"]) for x in sj["gates"].values())}

hist = [json.loads(l) for l in (R / "v12/history.jsonl").read_text().splitlines() if l.strip()]
inv["v12_history"] = {"entries": len(hist), "tags": [h["tag"] for h in hist],
                      "c14_records_with_accepted_equivalence": [
                          {"tag": h["tag"], "sha256": h["sha256"], "accepted_equivalence": h.get("accepted_equivalence")}
                          for h in hist if h["tag"] in ("c14", "c14_vs_v110")]}

PY = str(REL / "venv/bin/python")
NODE = HOME + "/.nvm/versions/node/v22.22.0/bin/node"
AS = HOME + "/.local/opt/cosmo-autosim/0.1.2/node_modules/@sakana-ai/autosim/dist/cli/main.js"
inv["tools"] = {
    "rust_toolchain_file": (S / "rust-toolchain.toml").read_text().strip(),
    "rustc_vV": out("rustc -vV", cwd=S), "cargo_V": out("cargo -V", cwd=S),
    "python_venv": clean(PY) + " " + out([PY, "-V"]), "pytest": out([PY, "-m", "pytest", "--version"]),
    "torch": out([PY, "-c", "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"]),
    "node": out([NODE, "--version"]), "autosim_cli": clean(AS), "autosim_present": Path(AS).exists(),
    "autosim_help_head": out([NODE, AS, "--help"])[:800],
    "etg": out("etg --version 2>&1 | head -1"), "ctxc": out("~/.local/bin/ctxc --help 2>&1 | head -2"),
    "ldr_mcp": out("command -v ctxc-ldr-mcp 2>&1"),
    "valgrind": out("valgrind --version"), "perf": out("perf --version"), "gh": out("gh --version | head -1"),
    "git": out("git --version"),
}
inv["hardware"] = {
    "cpu": out("lscpu | grep 'Model name' | sed 's/.*: *//'"), "nproc": os.cpu_count(),
    "mem_total": out("grep MemTotal /proc/meminfo"), "kernel": platform.release(),
    "gpu": out("nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader"),
}
ext = "/mnt/extdrive/QuartzResearch"
inv["external"] = {
    "mount": out("findmnt -no SOURCE,FSTYPE /mnt/extdrive"), "df_size_used_avail": out("df -B1 --output=size,used,avail /mnt/extdrive | tail -1"),
    "v110_release_backups_manifest": out(f"cat {ext}/quartz_v110_release_backups/MANIFEST.sha256"),
    "v12_opt_backups_manifest": out(f"cat {ext}/quartz_v12_opt_backups/MANIFEST.sha256"),
    "v12_plan_backup_listing": out(f"ls {ext}/quartz_v12_plan_20261215 | head -10"),
}
inv["active"] = {
    "loadavg": open("/proc/loadavg").read().split()[:3],
    "top_cpu": [clean(x) for x in out("ps -eo user,pid,pcpu,etime,comm --sort=-pcpu | head -12").splitlines()],
    "gpu_apps": out("nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader"),
    "quiet_watcher": out("ps -o pid,etime,cmd -p 282598 | tail -n +2 | cut -c1-120"),
    "quiet_watcher_log_tail": [clean(x) for x in out(f"tail -2 {R}/logs/quiet_rerun.log").splitlines()],
    "storage": out("git research status", cwd=S),
}
json.dump(inv, sys.stdout, indent=1)
print()
