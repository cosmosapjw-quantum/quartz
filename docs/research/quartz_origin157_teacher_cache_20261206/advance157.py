from pathlib import Path
import json, os, shutil, subprocess, time
import common157 as c

expected = ["C01"]
while "C01" not in [
    json.loads(x)["stage"]
    for x in (c.BACKUP / "PUBLICATION157.jsonl").read_text().splitlines()
]:
    time.sleep(2)
cache = c.RUN.parent / "quartz157_build_cache_20261206"
cache.mkdir(exist_ok=True)
source = c.RUN / "async157/target/debug/quartz_async_credit_fixture"
target = c.RUN / "async157/green_1796494660766058123/quartz_async_credit_fixture"
shutil.copyfile(source, target)
target.chmod(0o755)
assert (
    c.sha(source)
    == c.sha(target)
    == "43541993629be5432b0c3ca728ac944fa738650a95fe37e0b02e4311d22983eb"
)
moves = []
for name in ("cargo_home", "target"):
    old = c.RUN / "async157" / name
    new = cache / name
    assert not old.is_symlink() and not new.exists()
    shutil.move(old, new)
    old.symlink_to(new, target_is_directory=True)
    moves.append({"from": str(old), "cache": str(new)})
c.write(
    c.RUN / "async157/CACHE_RELOCATION157.json",
    {
        "reason": "reproducible build/dependency caches separated from immutable scientific evidence; original red/green sources, failures, logs retained",
        "moves": moves,
        "green_binary_sha256": c.sha(target),
        "cache_deleted": False,
    },
)
candidates = c.read(c.D / "CANDIDATES157.json")
candidates.update(
    {
        "C02": {
            "name": "Gram-isometric native gradient compression",
            "equation": "K_ij=(e_i.e_j)(h_i.h_j)=Z_i.Z_j; J(g)=J(Z) in exact arithmetic",
            "consumer": "shadow157 current-gradient Gram factor fed to Rust allocation157",
            "lineage": ["N156-R04", "N156-R07"],
            "novelty_scope": "concrete root-gradient input compression for the new exact variance objective; generic Gram algebra inherited",
            "status": "derived_implementation_verified_on_controls",
        },
        "C03": {
            "name": "constrained exploration-floor search",
            "equation": "epsilon*=argmin_grid J((1-epsilon)p*+epsilon u); J(selected)<=J(epsilon=.2)",
            "consumer": "harness157 finite current-gradient epsilon frontier reserve",
            "lineage": ["N156-R04"],
            "novelty_scope": "finite constrained grid consumer for mean-subtracted objective; current production floor remains fixed",
            "status": "derived_reserve",
        },
        "C04": {
            "name": "variance-cost Pareto envelope",
            "equation": "(C_i<=C_j and V_i<=V_j) => V_i+lambda C_i<=V_j+lambda C_j for lambda>=0",
            "consumer": "harness157 resource-conditioned replay frontier",
            "lineage": ["N156-R04", "N156-R07"],
            "novelty_scope": "explicit separate-cost current-gradient frontier; generic Pareto theory inherited",
            "status": "derived_reserve",
        },
    }
)
c.write(c.D / "CANDIDATES157.json", candidates)
c.checkpoint(
    "C02",
    "bind equations to guarded native and training consumers",
    candidates["C02"],
    extra=("src/mcts_server.rs",),
)
subprocess.run(
    [str(c.ROOT / "venv/bin/python"), str(c.D / "research157.py"), "prepare"],
    cwd=c.ROOT,
    check=True,
)
c.checkpoint(
    "C03", "freeze identities and numerical acceptance contracts", candidates["C03"]
)
c.checkpoint(
    "C04", "bind full-process cost DAG and controlled execution", candidates["C04"]
)
subprocess.run(
    [
        str(c.ROOT / "venv/bin/python"),
        str(c.D / "launch157.py"),
        "teachers",
        "--workers",
        "1",
    ],
    cwd=c.ROOT,
    check=True,
)
subprocess.run(
    [
        str(c.ROOT / "venv/bin/python"),
        str(c.D / "launch157.py"),
        "fit",
        "--workers",
        "1",
    ],
    cwd=c.ROOT,
    check=True,
)
