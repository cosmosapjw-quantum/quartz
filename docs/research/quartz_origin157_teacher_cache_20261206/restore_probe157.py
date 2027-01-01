import sys, json, subprocess, hashlib
from pathlib import Path

repo = Path(sys.argv[1])
base = Path(sys.argv[2])
raw = Path(sys.argv[3])
d = repo / "docs/research/quartz_origin157_teacher_cache_20261206"
sys.path.insert(0, str(d))
import common157 as c

c.DATA = base / "active156/data"
c.RUN = raw
import research157 as r

r.guard()
from fit157 import verify_archive

archives = []
for p in (raw / "learning157/gradients/gomoku7/1575101").glob("*/gradients.npz"):
    m = verify_archive(p)
    archives.append({"path": str(p), "sha256": r.sha(p), "steps": m["stream_steps"]})
assert len(archives) == 6
lane = "gomoku7"
model = r.model(lane, 1575101, "PC")
n = r.Native(raw / "restore_native_probe.jsonl")
try:
    root = r.roots(lane, "calibration")[0]
    n.open(lane, root["history"], root["initial_options"], features=True)
    answer = n.search(r.ARMS["F"], model, 8, 1579001, resource="fixed_logical")
    net = r.L.load_net(model, r.L.model_identity(model)["n_actions"])
    inference = r.L.check_inference(net, n.state, answer)
finally:
    life = n.close()
assert life["exit_code"] == 0
engines = []
for rel, args, stdin, token in [
    ("stockfish/stockfish", [], "uci\nisready\nquit\n", "readyok"),
    ("gnugo/gnugo", ["--mode", "gtp", "--quiet"], "protocol_version\nquit\n", "= 2"),
]:
    p = c.DATA / "external_assets/runtime" / rel
    v = subprocess.run(
        [str(p), *args], input=stdin, text=True, capture_output=True, timeout=15
    )
    assert v.returncode == 0 and token in v.stdout
    engines.append(
        {"binary_sha256": r.sha(p), "exit": v.returncode, "response": v.stdout}
    )
allocator = raw / "shadow157/allocation157"
v = subprocess.run(
    [str(allocator)],
    input="2 1 0.2\n0.5 1 1\n0.5 4 -1\n",
    text=True,
    capture_output=True,
    timeout=10,
)
assert v.returncode == 0
allocation = json.loads(v.stdout)
async_identity = "43541993629be5432b0c3ca728ac944fa738650a95fe37e0b02e4311d22983eb"
asyncbins = [
    p
    for p in (raw / "async157").rglob("quartz_async_credit_fixture")
    if r.sha(p) == async_identity
]
assert asyncbins, "verified green fixture missing"
stdout_path = raw / "restore_async_stdout.bin"
stderr_path = raw / "restore_async_stderr.bin"
with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
    v = subprocess.Popen(
        [str(asyncbins[0])], stdin=subprocess.PIPE, stdout=stdout, stderr=stderr
    )
    try:
        async_exit = v.wait(timeout=15)
    except BaseException:
        v.kill()
        v.wait()
        raise
    finally:
        v.stdin.close()
assert async_exit == 0
stderr = stderr_path.read_text(encoding="utf-8")
records = [
    json.loads(line.split("ASYNC157_RESULT=", 1)[1])
    for line in stderr.splitlines()
    if "ASYNC157_RESULT=" in line
]
assert records, "green fixture result record missing"
async_receipt = {
    "source_binary_sha256": async_identity,
    "exit_code": async_exit,
    "stdout_sha256": r.sha(stdout_path),
    "stdout_bytes": stdout_path.stat().st_size,
    "stderr_sha256": r.sha(stderr_path),
    "records": records,
    "stdin_contract": "silent open pipe until process exits",
}
corrected = None
if (d / "INTEGRATED_ENGINE157.json").exists():
    receipts = list((raw / "integration157").rglob("INTEGRATION157.json"))
    assert len(receipts) == 1
    original = r.read(receipts[0])
    binary = receipts[0].with_name("mcts_demo157")
    assert (
        original["status"] == "pass_scoped"
        and r.sha(binary) == original["binary"]["sha256"]
    )
    for rel, h in original["source_manifest"].items():
        assert r.sha(repo / rel) == h
    inputs = r.read(d / "GO_SNAPBACK_INPUT157.json")
    assert r.sha(d / "GO_SNAPBACK_INPUT157.json") == original["go_input_sha256"]
    native = r.L.Native(
        binary=binary, log=raw / "restore_corrected_go.jsonl", timeout=30
    )
    try:
        before = native.open(
            inputs["lane"], inputs["history"], inputs["initial_options"], features=False
        )
        assert before["metadata"]["board"] == inputs["native_before_board"]
        assert any(
            row["move_id"] == inputs["failed_native_action"] for row in before["legal"]
        )
        after = native.step(inputs["failed_native_action"], features=False)
        assert (
            after["metadata"]["board"] == inputs["gnu_after_board"]
            and after["native_hash"] == inputs["native_proposed_hash"]
        )
    finally:
        corrected_life = native.close()
    assert corrected_life["exit_code"] == 0
    old_binary = r.R0.BINARY
    r.R0.BINARY = binary
    native = None
    try:
        native = r.Native(raw / "restore_corrected_model.jsonl")
        native.open("gomoku7", [], features=True)
        corrected_answer = native.search(
            r.ARMS["F"], model, 16, 1579001, resource="fixed_logical"
        )
        corrected_inference = r.L.check_inference(net, native.state, corrected_answer)
    finally:
        try:
            if native is not None:
                corrected_model_life = native.close()
        finally:
            r.R0.BINARY = old_binary
    assert corrected_model_life["exit_code"] == 0
    fixture = raw / "ko157/green_02/go_fixture157"
    fixture_input = fixture.with_name("input.json")
    expected = r.read(fixture.with_name("RESULT157.json"))
    assert r.sha(fixture) == expected["binary_sha256"]
    test = subprocess.run(
        [str(fixture), str(fixture_input)], capture_output=True, text=True, timeout=30
    )
    assert test.returncode == 0
    tests = json.loads(test.stdout.strip().splitlines()[-1])
    assert tests["passed"] == 9 and tests["failed"] == 0
    corrected = {
        "binary_sha256": r.sha(binary),
        "source_files_verified": len(original["source_manifest"]),
        "native_go_exit": corrected_life["exit_code"],
        "snapback_after_hash": after["native_hash"],
        "native_model_exit": corrected_model_life["exit_code"],
        "inference": corrected_inference,
        "green_fixture_binary_sha256": r.sha(fixture),
        "green_fixture": tests,
        "scientific_inputs_from_backup_only": True,
    }
print(
    json.dumps(
        {
            "native_exit": life["exit_code"],
            "native_answer": answer,
            "inference": inference,
            "restored_model_sha256": r.sha(model),
            "gradient_archives": archives,
            "engine_probes": engines,
            "allocation": allocation,
            "async": async_receipt,
            "corrected157": corrected,
            "data_prefix": str(c.DATA),
            "sources_prefix": str(repo),
            "runtime_interpreter": sys.executable,
        }
    )
)
