"""Origin165 engine binding (adapted from engine164.py).

Differences: the Origin164 executable is an immutable parent reference (e7e14d95...);
extra_env accepts QUARTZ160_* through QUARTZ165_* and GLIBC_TUNABLES;
Origin164 and earlier run directories are read-only; seeds use the "origin165" namespace;
REPAIR16_165 combines REPAIR14_INHERITED164 with D4-komi repaired REPAIR_CN2_165 (go9_cn, go13_cn);
ABINITIO8_165 spans all 6 game families for 100% teacher-free ab-initio small-NN training.
"""

from pathlib import Path
import hashlib
import json
import os
import struct
import sys
import time

for _key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_key] = "1"

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin165_abinitio_komi_v5eb_run_20261208"
RUN164 = ROOT.parent / "quartz_origin164_symmetry_regating_hetero_run_20261208"
RUN163 = ROOT.parent / "quartz_origin163_fanout_gate_lazy_run_20261208"
RUN162 = ROOT.parent / "quartz_origin162_decision_rule_run_20261208"
RUN161 = ROOT.parent / "quartz_origin161_distill_deploy_run_20261207"
RUN160 = ROOT.parent / "quartz_origin160_complete_cost_run_20261207"
RUN159 = ROOT.parent / "quartz_origin159_compact_search_run_20261207"
DATA = Path("/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data")
EXT_RUNTIME = DATA / "external_assets" / "runtime"
RUN157 = ROOT.parent / "quartz_origin157_teacher_cache_run_20261206"
RUN158 = ROOT.parent / "quartz_origin158_variance_reuse_run_20261206"
BINARY157 = RUN157 / "integration157/1796498687534812664/mcts_demo157"
BINARY157_SHA = "9847d014a312a264a34ffe0aa5b070a48ed1cca755bfa12415f762a32e543066"
BINARY159 = RUN159 / "native159/mcts_demo159"
BINARY159_SHA = "75fb7d76dfc1455a4e0a7558b38dcfc3fa9480985a7830db246f7967242d0e73"
BINARY160 = RUN160 / "native160/mcts_demo160"
BINARY160_SHA = "fc33e4a10cd052a27d3e091310e0fa082a122a708bee72b7a462b0b677c6e1b7"
BINARY161 = RUN161 / "native161/mcts_demo161"
BINARY161_SHA = "988608b7d9eb54e00151b76ea4692861fdcc42115865df060305c5ce3355eaec"
BINARY162 = RUN162 / "native162/mcts_demo162"
BINARY162_SHA = "f4b04a4a9ef58f66b92256aaddca17885696b25e6cfd1971a015e60e49ef039d"
BINARY163 = RUN163 / "native163/mcts_demo163"
BINARY163_SHA = "c6e00bb8531e4dc32cd43da97bd1a68fe740cf780c58bfe489f752f49f2ee222"
BINARY164 = RUN164 / "native164/mcts_demo164"
BINARY164_SHA = "e7e14d95c2353cd9652617aec6d60dda891eced3a2c2592d927a653cc5a0a6a6"
BINARY165 = RUN / "native165/mcts_demo165"
OUT164 = RUN164 / "learning164"
OUT163 = RUN163 / "learning163"
OUT162 = RUN162 / "learning162"
OUT161 = RUN161 / "learning161"
OUT160 = RUN160 / "learning160"
OUT159 = RUN159 / "learning159"
WIDTHS = (2, 4, 8, 16, 32, 64, 128)
D_IN = 256
ARM_FRESH = "cpu_fresh156"
ARM_MEMORY = "cpu_memory156"

REPAIR8_163 = (
    "go13_cn",
    "go13_kr",
    "go19_cn",
    "go19_jp",
    "go19_kr",
    "gomoku15_caro",
    "rapfi15",
    "gomoku15_free",
)
REPAIR8_164 = (
    "gomoku15_omok",
    "go9_jp",
    "gomoku7",
    "gomoku15_renju",
    "go13_jp",
    "gomoku15_std",
    "go9_cn",
    "go9_kr",
)
REPAIR16 = REPAIR8_163 + REPAIR8_164
REPAIR_CN2_165 = ("go9_cn", "go13_cn")
REPAIR14_INHERITED164 = tuple(l for l in REPAIR16 if l not in REPAIR_CN2_165)
ABINITIO8_165 = (
    "tictactoe",
    "gravity_connect4",
    "hex5",
    "chess",
    "gomoku7",
    "gomoku15_omok",
    "go9_jp",
    "go9_cn",
)
LARGE12 = (
    "go13_cn",
    "go13_jp",
    "go13_kr",
    "go19_cn",
    "go19_jp",
    "go19_kr",
    "gomoku15_caro",
    "gomoku15_free",
    "gomoku15_omok",
    "gomoku15_renju",
    "gomoku15_std",
    "rapfi15",
)

sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "docs/research/quartz_consolidation_20261205"))
import consolidation_runtime156 as relocation  # noqa: E402

R0 = relocation.load_context(ROOT, DATA, RUN / "inherited_context")
L = R0.L
family = R0.family
FAMILIES = ("chess", "connect4", "go", "gomoku", "hex", "tictactoe")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w") as stream:
        stream.write(
            json.dumps(value, sort_keys=True, indent=1, allow_nan=False) + "\n"
        )
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def lanes():
    return list(R0.lanes())


def seed(*items):
    return L.stable_seed("origin165", *items)


def frozen_model(lane):
    return DATA / "frozen_models" / f"{lane}.bin"


def repaired164_model(lane):
    p = RUN164 / "models164" / "repaired" / f"{lane}.bin"
    return p if p.exists() else frozen_model(lane)


def repaired_model(lane):
    p = RUN / "models165" / "repaired" / f"{lane}.bin"
    return p if p.exists() else repaired164_model(lane)


def abinitio_model(lane, width, gen):
    return (
        RUN
        / "models165"
        / "abinitio"
        / f"w{int(width)}"
        / f"gen{int(gen)}"
        / f"{lane}.bin"
    )


def parameter_count(hidden, actions):
    return D_IN * hidden + hidden + hidden * actions + actions + hidden + 1


_DIGESTS = {}


def model_identity(path):
    path = Path(path)
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:8] != b"QZ139MLP":
        raise L.ContractError("invalid SmallNet header")
    dim, hidden, actions = struct.unpack("<III", raw[8:20])
    if (
        dim != D_IN
        or hidden not in WIDTHS
        or len(raw) != 20 + 4 * parameter_count(hidden, actions)
    ):
        raise L.ContractError("invalid SmallNet shape or byte count")
    digest = hashlib.sha256(raw).hexdigest()
    if digest not in _DIGESTS:
        _DIGESTS[digest] = L.fnv1a64(raw)
    return dict(
        path=str(path),
        sha256=digest,
        bytes=len(raw),
        native_digest=_DIGESTS[digest],
        n_actions=actions,
        hidden=hidden,
    )


def model_identity152(path):
    value = model_identity(path)
    value.pop("hidden")
    return value


L.model_identity = model_identity152
_BOUND = {}
_EVENT152 = L.event


def protocol_log(mode):
    if mode == "full":
        L.event = _EVENT152
    elif mode == "lifetime":

        def lifetime_only(path, obj):
            if obj.get("event") in ("spawn", "exit", "timeout"):
                _EVENT152(path, obj)

        L.event = lifetime_only
    else:
        raise ValueError("unknown protocol log mode")


_ALLOWED_PREFIXES = (
    "QUARTZ159_",
    "QUARTZ160_",
    "QUARTZ161_",
    "QUARTZ162_",
    "QUARTZ163_",
    "QUARTZ164_",
    "QUARTZ165_",
)


def bind_binary(path, digest=None, kernel=None, profile=False, extra_env=None):
    path = Path(path)
    actual = sha(path)
    if digest is not None and actual != digest:
        raise ValueError("native executable identity changed: " + str(path))
    if kernel not in (None, "reference", "transposed"):
        raise ValueError("unknown evaluator kernel")
    R0.BINARY = path
    L.BINARY = path
    L.Native.__init__.__defaults__ = (path, None, 60)
    for key in [
        k for k in L.ENV if k.startswith(_ALLOWED_PREFIXES) or k == "GLIBC_TUNABLES"
    ]:
        L.ENV.pop(key, None)
    if kernel is not None:
        L.ENV["QUARTZ159_EVAL"] = kernel
    if profile:
        L.ENV["QUARTZ159_EVAL_PROFILE"] = "1"
    for key, value in (extra_env or {}).items():
        if not (key.startswith(_ALLOWED_PREFIXES[1:]) or key == "GLIBC_TUNABLES"):
            raise ValueError(
                "extra_env accepts QUARTZ160_*..QUARTZ165_* and GLIBC_TUNABLES only"
            )
        L.ENV[key] = str(value)
    _BOUND.clear()
    _BOUND.update(
        path=str(path),
        sha256=actual,
        kernel=kernel or "reference_default",
        profile=bool(profile),
        extra_env=dict(sorted((extra_env or {}).items())),
    )
    return dict(_BOUND)


class Native(R0.Native):
    def __init__(self, log, timeout=120):
        if not _BOUND:
            raise ValueError("bind_binary() must be called first")
        super().__init__(log, timeout)
        if (
            Path(os.readlink(f"/proc/{self.p.pid}/exe")).resolve()
            != Path(_BOUND["path"]).resolve()
        ):
            self.close()
            raise ValueError("actual consumer launched a different binary")

    def fixed(self, model, iterations, sd, scores=False, arm=ARM_FRESH):
        return self.search(
            arm,
            model,
            int(iterations),
            int(sd),
            resource="fixed_logical",
            include_scores=scores,
            logical_limit=int(iterations),
            physical_cap=4096,
        )

    def physical(
        self, model, evaluations, sd, scores=False, arm=ARM_FRESH, logical_limit=8192
    ):
        return self.search(
            arm,
            model,
            int(logical_limit),
            int(sd),
            resource="fixed_logical",
            include_scores=scores,
            logical_limit=int(logical_limit),
            physical_cap=int(evaluations),
        )

    def forget(self):
        self.operations.clear()

    def cpu(
        self, model, budget_ns, sd, scores=False, arm=ARM_FRESH, logical_limit=8192
    ):
        return self.search(
            arm,
            model,
            4096,
            int(sd),
            resource="cpu",
            include_scores=scores,
            cpu_budget_ns=int(budget_ns),
            logical_limit=int(logical_limit),
            physical_cap=4096,
        )


_VALIDATE156 = Native.search.__globals__["validate_search"]


def validate_search160(
    state,
    response,
    arm,
    identity,
    physical_cap,
    logical_limit,
    budget,
    include_scores=False,
):
    r = response["search"]
    if not r.get("root_minimum_contract"):
        return _VALIDATE156(
            state,
            response,
            arm,
            identity,
            physical_cap,
            logical_limit,
            budget,
            include_scores,
        )
    if state["terminal"]:
        raise L.ContractError("root-minimum receipt on a terminal state")
    if (
        r["iterations"] < 1
        or r["stop_reason"] == "cpu_budget_root_minimum"
        or r["cpu_exhausted_before_simulation"]
    ):
        raise L.ContractError("root-minimum contract violated")
    excess = max(0, r["initialization_cpu_ns"] - budget)
    patched = dict(response)
    patched["search"] = dict(
        r,
        final_completed_quantum_cpu_ns=r["final_completed_quantum_cpu_ns"] + excess,
        max_completed_quantum_cpu_ns=max(
            r["max_completed_quantum_cpu_ns"],
            r["final_completed_quantum_cpu_ns"] + excess,
        ),
    )
    _VALIDATE156(
        state,
        patched,
        arm,
        identity,
        physical_cap,
        logical_limit,
        budget,
        include_scores,
    )
    return r


Native.search.__globals__["validate_search"] = validate_search160


def invocation_cost(function):
    import resource

    def total():
        own = resource.getrusage(resource.RUSAGE_SELF)
        kids = resource.getrusage(resource.RUSAGE_CHILDREN)
        return own.ru_utime + own.ru_stime + kids.ru_utime + kids.ru_stime

    cpu0, wall0 = total(), time.perf_counter()
    value = function()
    return value, dict(
        whole_command_cpu_s=total() - cpu0,
        wall_s=time.perf_counter() - wall0,
        boundary="RUSAGE_SELF+RUSAGE_CHILDREN; nested clocks are subsets",
    )


def minor_faults(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[7])
