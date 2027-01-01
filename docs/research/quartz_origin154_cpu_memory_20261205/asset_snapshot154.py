#!/usr/bin/env python3
"""Verified154 external assets and bounded relocated-engine diagnostics.

Source paths are provenance. Runtime inputs are verified regular files under RUN.
Ordinary OS libraries and the declared Python/Torch/NumPy environment are ambient.
"""

from pathlib import Path
import argparse
import copy
import datetime
import hashlib
import importlib.util
import json
import os
import re
import resource
import shutil
import stat
import subprocess
import sys
import time
import traceback

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin154_cpu_memory_run_20261205"
PARENT_RUN = ROOT.parent / "quartz_origin153_demand_memory_run_20261204"
PARENT_DOCS = ROOT / "docs/research/quartz_origin153_demand_memory_20261204"
OLD_RUN = ROOT.parent / "quartz_origin152_adaptive_memory_run_20261204"
HELPER_REL = Path(
    "docs/research/quartz_origin152_adaptive_memory_20261204/external152.py"
)
HELPER_SHA = "b7a21c9da0b5fa50f8ae1bd45bf0b41d8299f5a31be093daef427df49946af19"
RUNTIME_REL = Path("external_assets/runtime")
MANIFEST_REL = Path("external_assets/ASSET_BACKUP154.json")
PREFIXES = [
    ("white", [24, 18, 1, 16, 17, 8, 15, 11, 4, 10, 12, 7, 21]),
    ("black", [24, 18, 8, 4, 17, 12, 6, 11, 13, 3, 7, 21, 22, 0]),
]


class AssetError(RuntimeError):
    pass


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


def write_once(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise AssetError("immutable154 asset receipt differs: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("x") as stream:
        stream.write(canonical(value))
    os.replace(partial, path)


def relative_path(value):
    p = Path(value)
    if p.is_absolute() or not p.parts or any(x in ("..", ".") for x in p.parts):
        raise AssetError("unsafe relative path: " + str(value))
    return p


def below(root, relative):
    root = Path(root).resolve()
    target = root / relative_path(relative)
    cursor = root
    for part in target.relative_to(root).parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise AssetError("runtime symlink forbidden: " + str(cursor))
    if not target.resolve(strict=False).is_relative_to(root):
        raise AssetError("runtime path escaped root")
    return target


def file_mode(value):
    mode = int(value, 8) if isinstance(value, str) else value
    if type(mode) is not int or not 0 <= mode <= 0o777:
        raise AssetError("unsupported runtime permission bits")
    return mode


def copy_verified(source, target, digest, size, mode):
    source, target = Path(source), Path(target)
    if (
        source.is_symlink()
        or not source.is_file()
        or source.stat().st_size != size
        or sha(source) != digest
    ):
        raise AssetError("copy source identity mismatch: " + str(source))
    mode = file_mode(mode)
    if target.is_symlink():
        raise AssetError("copy target symlink forbidden")
    if target.exists():
        if (
            target.stat().st_size != size
            or sha(target) != digest
            or stat.S_IMODE(target.stat().st_mode) != mode
        ):
            raise AssetError("existing runtime identity/mode mismatch: " + str(target))
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    with source.open("rb") as incoming, partial.open("xb") as outgoing:
        shutil.copyfileobj(incoming, outgoing, 1048576)
    if partial.stat().st_size != size or sha(partial) != digest:
        raise AssetError("copied bytes failed identity check")
    partial.chmod(mode)
    os.replace(partial, target)
    return True


def snapshot_sources(sources, run_dir):
    """Pure path-to-CAS operation; sources is an explicitly enumerated mapping."""
    run_dir = Path(run_dir)
    rows, objects = {}, {}
    for index, (original, spec) in enumerate(sorted(sources.items()), 1):
        source = Path(original)
        if not source.is_file():
            raise AssetError("required source missing: " + original)
        before = source.stat()
        if before.st_size > 2 * 1024**3:
            raise AssetError("single asset exceeds2GB; report before copy: " + original)
        digest = sha(source)
        if spec.get("expected_sha256") and digest != spec["expected_sha256"]:
            raise AssetError("frozen source changed: " + original)
        resolved = source.resolve(strict=True)
        rel = Path("external_assets/sha256") / digest
        target = below(run_dir, rel)
        copy_verified(resolved, target, digest, before.st_size, 0o444)
        after = source.stat()
        if (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        ) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise AssetError("source changed during snapshot: " + original)
        row = dict(
            sha256=digest,
            bytes=after.st_size,
            source_mode=oct(stat.S_IMODE(after.st_mode)),
            resolved_source_path=str(resolved),
            source_is_symlink=source.is_symlink(),
            source_symlink_target=os.readlink(source) if source.is_symlink() else None,
            snapshot_relative_to_run=str(rel),
            snapshot_mode="0o444",
            roles=spec.get("roles", []),
            labels=spec.get("labels", []),
            selection=spec.get("selection", []),
            snapshot_sha256_verified=True,
        )
        file_mode(row["source_mode"])
        rows[original] = row
        objects[digest] = dict(bytes=after.st_size, relative_to_run=str(rel))
        if index % 25 == 0:
            print(
                "ASSET_PROGRESS",
                json.dumps(dict(source_paths=index, unique_objects=len(objects))),
                flush=True,
            )
    return rows, objects


def source_inventory(root=ROOT):
    root = Path(root)
    parent_docs = root / "docs/research/quartz_origin153_demand_memory_20261204"
    parent_run = root.parent / PARENT_RUN.name
    old_run = root.parent / OLD_RUN.name
    parent_manifest_path = parent_docs / "ASSET_BACKUP153.json"
    parent = read(parent_manifest_path)
    inventory = read(root / HELPER_REL.parent / "INVENTORY152.json")
    sources = {}
    for path, row in parent["source_to_snapshot"].items():
        sources[path] = dict(
            expected_sha256=row["sha256"],
            roles=row["roles"],
            labels=row["labels"],
            selection=row["selection"],
        )

    def add(path, role, label, expected=None):
        path = str(path)
        entry = sources.setdefault(
            path,
            dict(
                expected_sha256=expected, roles=[], labels=[], selection=["selected154"]
            ),
        )
        if expected and entry.get("expected_sha256") not in (None, expected):
            raise AssetError("conflicting source identity")
        if expected:
            entry["expected_sha256"] = expected
        for key, value in (("roles", role), ("labels", label)):
            if value not in entry[key]:
                entry[key].append(value)
        return path

    eng = inventory["asset_registry_checks"]
    rapfi = Path(
        parent["required_asset_coverage"]["pbrain-rapfi-linux-clang-avx2"][
            "source_path"
        ]
    )
    mohex = Path(eng["mohex"]["path"])
    mohex_src = root.parent / "quartz_multigame_assets_20261130/mohex-src"
    data = sorted(p for p in (mohex_src / "share").iterdir() if p.is_file())
    if len(data) != 19:
        raise AssetError("expected19 frozen MoHex share files; inventory changed")
    for path in data:
        add(path, "mohex_runtime_data", path.name)
    for name in [
        "src/mohex/MoHexPlayer.cpp",
        "src/mohex/MoHexEngine.cpp",
        "src/hex/Resistance.cpp",
        "src/hex/BenzenePlayer.cpp",
        "src/util/Misc.cpp",
        "src/util/lssolve.cpp",
    ]:
        add(mohex_src / name, "mohex_selected_source_provenance", name)
    flags = mohex.parent / "CMakeFiles/mohex.dir/flags.make"
    if flags.is_file():
        add(flags, "mohex_build_provenance", "flags.make")

    old_plan_path = old_run / "external152/PLAN.json"
    old_panel_path = old_run / "learning152/PANEL152.json"
    parent_external_path = parent_run / "external153/PLAN.json"
    parent_external = read(parent_external_path)
    frozen = {}
    for name, path, rel in [
        ("opening_plan152", old_plan_path, "inputs/PLAN152.json"),
        ("opening_panel152", old_panel_path, "inputs/PANEL152.json"),
        ("external_plan153", parent_external_path, "inputs/EXTERNAL_PLAN153.json"),
        ("learning_plan153", parent_docs / "PLAN153.json", "inputs/PLAN153.json"),
    ]:
        frozen[name] = dict(
            source_path=add(path, "frozen_parent_input", name),
            relative_to_run="frozen153/" + rel,
        )
    for lane in sorted(parent_external["openings"]):
        directory = parent_run / "learning153/models" / lane / "1535101"
        for name in ["R.bin", "R.fit.json", "init.bin"]:
            key = lane + "/" + name
            path = directory / name
            frozen[key] = dict(
                source_path=add(path, "frozen_parent_model_provenance", key),
                relative_to_run=f"frozen153/learning153/models/{lane}/1535101/{name}",
            )
        path = parent_run / "learning153/teachers" / (lane + ".json")
        frozen[lane + "/teacher"] = dict(
            source_path=add(path, "frozen_parent_teacher", lane),
            relative_to_run=f"frozen153/learning153/teachers/{lane}.json",
        )

    runtime = {}

    def runtime_entry(key, source, relative):
        source = str(source)
        if source not in sources:
            add(source, "selected_runtime_input", key)
        runtime[key] = dict(source_path=source, relative_to_runtime=relative)

    for key, rel in [
        ("stockfish", "stockfish/stockfish"),
        ("gnugo", "gnugo/gnugo"),
        ("c4solver", "pons/c4solver"),
        ("7x6_small.book", "pons/7x6_small.book"),
        ("mohex", "mohex/mohex"),
        ("pbrain-rapfi", "rapfi_nnue/pbrain-rapfi"),
        ("mix9svqfreestyle_bsmix.bin.lz4", "rapfi_nnue/mix9svqfreestyle_bsmix.bin.lz4"),
        ("NN7_X1", "nn7/NN7_X1.pt"),
    ]:
        runtime_entry(key, eng[key]["path"], rel)
    for path in data:
        runtime_entry("mohex_data/" + path.name, path, "mohex/" + path.name)
    for path in [
        rapfi,
        rapfi.parent / "config.toml",
        rapfi.parent / "model210901.bin",
        *sorted(rapfi.parent.glob("mix9svq*.bin.lz4")),
    ]:
        runtime_entry("rapfi_search/" + path.name, path, "rapfi_search/" + path.name)
    pyspiel = [p for p in sources if p.endswith("/pyspiel.so")]
    if len(pyspiel) != 1:
        raise AssetError("one frozen pyspiel extension required")
    runtime_entry(
        "pyspiel", pyspiel[0], "open_spiel/venv/lib/python3.12/site-packages/pyspiel.so"
    )
    meta = dict(
        parent_manifest_sha256=sha(parent_manifest_path),
        parent_source_head="e32108111b7ae665b57efe041fb937d45e7a0d47",
        mohex_source_head=subprocess.check_output(
            ["git", "-C", str(mohex_src), "rev-parse", "HEAD"], text=True
        ).strip(),
        mohex_share_files=19,
        frozen_parent_lanes=sorted(parent_external["openings"]),
        required_named_inputs=parent["required_asset_coverage"],
        runtime_seams=parent["runtime_seams"],
    )
    return sources, runtime, frozen, meta


def verify_snapshot(run_dir, manifest):
    run_dir = Path(run_dir)
    verified = set()
    for original, row in manifest["source_to_snapshot"].items():
        digest = row["sha256"]
        if re.fullmatch("[0-9a-f]{64}", digest) is None:
            raise AssetError("invalid CAS digest")
        path = below(run_dir, row["snapshot_relative_to_run"])
        if (
            not path.is_file()
            or path.stat().st_size != row["bytes"]
            or stat.S_IMODE(path.stat().st_mode) != 0o444
        ):
            raise AssetError("snapshot metadata mismatch: " + original)
        if digest not in verified:
            if sha(path) != digest:
                raise AssetError("snapshot byte identity mismatch")
            verified.add(digest)
    return dict(
        source_paths=len(manifest["source_to_snapshot"]), unique_objects=len(verified)
    )


def materialize_runtime154(run_dir, manifest, runtime_dir=None):
    run_dir = Path(run_dir)
    runtime_dir = (
        Path(runtime_dir) if runtime_dir is not None else run_dir / RUNTIME_REL
    )
    verify_snapshot(run_dir, manifest)
    result = {}
    for key, entry in manifest["runtime"].items():
        row = manifest["source_to_snapshot"][entry["source_path"]]
        source = below(run_dir, row["snapshot_relative_to_run"])
        target = below(runtime_dir, entry["relative_to_runtime"])
        copy_verified(source, target, row["sha256"], row["bytes"], row["source_mode"])
        result[key] = dict(
            path=str(target),
            sha256=row["sha256"],
            bytes=row["bytes"],
            mode=file_mode(row["source_mode"]),
        )
    for key, entry in manifest["frozen_inputs"].items():
        row = manifest["source_to_snapshot"][entry["source_path"]]
        source = below(run_dir, row["snapshot_relative_to_run"])
        target = below(run_dir, entry["relative_to_run"])
        copy_verified(source, target, row["sha256"], row["bytes"], row["source_mode"])
    return dict(
        runtime_root=str(runtime_dir.resolve()),
        entries=result,
        symlinks_created=0,
        scope="Copied project assets; OS shared libraries and declared Python packages remain ambient",
    )


def runtime_paths(run_dir=RUN, runtime_dir=None):
    run_dir = Path(run_dir)
    manifest = read(run_dir / MANIFEST_REL)
    runtime_dir = (
        Path(runtime_dir) if runtime_dir is not None else run_dir / RUNTIME_REL
    )
    paths = {}
    for key, entry in manifest["runtime"].items():
        row = manifest["source_to_snapshot"][entry["source_path"]]
        path = below(runtime_dir, entry["relative_to_runtime"])
        if (
            not path.is_file()
            or path.stat().st_size != row["bytes"]
            or sha(path) != row["sha256"]
        ):
            raise AssetError("runtime identity mismatch: " + key)
        if stat.S_IMODE(path.stat().st_mode) != file_mode(row["source_mode"]):
            raise AssetError("runtime mode mismatch: " + key)
        paths[key] = path
    return manifest, paths


def snapshot_assets154(root=ROOT, run_dir=RUN, docs_dir=D):
    root, run_dir, docs_dir = Path(root), Path(run_dir), Path(docs_dir)
    destination = run_dir / MANIFEST_REL
    if destination.exists():
        manifest = read(destination)
        verify_snapshot(run_dir, manifest)
        if sha(destination) != sha(docs_dir / "ASSET_BACKUP154.json"):
            raise AssetError("docs/RUN manifest mismatch")
        return manifest
    sources, runtime, frozen, meta = source_inventory(root)
    rows, objects = snapshot_sources(sources, run_dir)
    for item in meta["required_named_inputs"].values():
        row = rows[item["source_path"]]
        if row["sha256"] != item["sha256"]:
            raise AssetError("required named input changed")
    manifest = dict(
        schema="origin154_external_asset_snapshot/v1",
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        snapshot_code_sha256=sha(__file__),
        source_to_snapshot=rows,
        objects=objects,
        runtime=runtime,
        frozen_inputs=frozen,
        **meta,
        totals=dict(
            source_paths=len(rows),
            unique_objects=len(objects),
            unique_object_bytes=sum(x["bytes"] for x in objects.values()),
            required_named_inputs=15,
            frozen_registry_entries=14,
            mohex_share_files=19,
            runtime_paths=len(runtime),
            frozen_input_paths=len(frozen),
        ),
        restore_contract="Verified regular referent bytes, original symlink metadata only; no escaping links",
        exclusions=[
            "Ordinary OS shared libraries and whole Python environments are ambient",
            "No games, inference, or native search is part of snapshotting",
        ],
    )
    write_once(destination, manifest)
    write_once(docs_dir / "ASSET_BACKUP154.json", manifest)
    return manifest


def clean_environment():
    env = os.environ.copy()
    for key in list(env):
        if key in ("PYTHONHOME", "PYTHONPATH") or key.startswith(
            (
                "QUARTZ_ORIGIN",
                "QUARTZ_MEMORY",
                "QUARTZ14",
                "QUARTZ150_",
                "QUARTZ151_",
                "QUARTZ152_",
                "QUARTZ153_",
                "QUARTZ154_",
            )
        ):
            env.pop(key, None)
    env.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONNOUSERSITE="1",
    )
    return env


def configured_protocols(
    root, run_dir, output_dir, runtime_dir=None, ambient_python=None
):
    root, run_dir, output_dir = Path(root), Path(run_dir), Path(output_dir)
    helper = root / HELPER_REL
    if sha(helper) != HELPER_SHA:
        raise AssetError("immutable engine helper changed")
    spec = importlib.util.spec_from_file_location(
        "_quartz154_asset_protocols_" + str(time.monotonic_ns()), helper
    )
    p = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p)
    manifest, paths = runtime_paths(run_dir, runtime_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    p.ROOT, p.RUN, p.OUT = root, run_dir, output_dir
    p.ENG = copy.deepcopy(p.ENG)
    for key in (
        "stockfish",
        "gnugo",
        "c4solver",
        "7x6_small.book",
        "mohex",
        "pbrain-rapfi",
        "mix9svqfreestyle_bsmix.bin.lz4",
        "NN7_X1",
    ):
        p.ENG[key]["path"] = str(paths[key])
    p.PY = str(ambient_python or sys.executable)
    p.ENV = clean_environment()
    p.ASSET = paths["pyspiel"].parents[4]
    selected = paths["rapfi_search/pbrain-rapfi-linux-clang-avx2"]
    p.RAPFI, p.RAPFI_DIR = selected, selected.parent
    base_rapfi, base_gtp = p.Rapfi, p.GTP

    class RuntimeRapfi(base_rapfi):
        def __init__(self, lane, log, deadline):
            self.n = 9 if lane == "gomoku9" else 15
            self.rule = (
                1 if lane == "gomoku15_std" else 4 if lane == "gomoku15_renju" else 0
            )
            self.p = p.Lines([selected], log, selected.parent)
            self.model_reported = []
            self.p.send(f"START {self.n}")
            response = self.p.until(
                lambda s: s.startswith("OK") or s.startswith("ERROR"), deadline
            )
            if response[-1].startswith("ERROR"):
                raise p.RuleError("Rapfi startup " + response[-1])
            for command in (
                f"INFO rule {self.rule}",
                "INFO timeout_turn 100",
                "INFO thread_num 1",
            ):
                self.p.send(command)

    class RepairedGTP(base_gtp):
        def __init__(self, engine, lane, log, deadline):
            super().__init__(engine, lane, log, deadline)
            if engine == "MoHex":
                # This GTP parser reads C++ bool with numeric0/1, not boolalpha.
                self.cmd("param_mohex perform_pre_search 0", deadline)
                # Preserve the original legal board after this build's fill-in
                # path produced a proven root with no valid move on both153
                # failed prefixes. UCT receives game.Board(), not synthetic ICE.
                self.cmd("param_mohex use_root_data 0", deadline)

    p.Rapfi, p.GTP = RuntimeRapfi, RepairedGTP
    return p, manifest, paths


def load_runtime_pyspiel(paths):
    directory = paths["pyspiel"].parent.resolve()
    sys.path.insert(0, str(directory))
    import pyspiel

    if Path(pyspiel.__file__).resolve() != paths["pyspiel"].resolve():
        raise AssetError("pyspiel came from undeclared live path")
    return pyspiel


def diagnose_mohex154(root=ROOT, run_dir=RUN, output_dir=None, runtime_dir=None):
    run_dir = Path(run_dir)
    if output_dir is None:
        output_dir = (
            run_dir
            / "external154/diagnostics"
            / (
                "mohex-"
                + datetime.datetime.now(datetime.timezone.utc).strftime(
                    "%Y%m%dT%H%M%S%f"
                )
            )
        )
    output_dir = Path(output_dir)
    p, manifest, paths = configured_protocols(root, run_dir, output_dir, runtime_dir)
    pyspiel = load_runtime_pyspiel(paths)
    source_diagnosis = read(
        Path(root)
        / "docs/research/quartz_origin154_cpu_memory_20261205/MOHEX154_DIAGNOSIS.json"
    )
    rows = []
    for index, (color, history) in enumerate(PREFIXES):
        log = output_dir / f"prefix{index}.gtp.jsonl"
        if log.exists():
            raise AssetError("diagnostic attempt log already exists")
        trace = output_dir / f"prefix{index}.openat"
        original_lines = p.Lines
        trace_binary = shutil.which("strace")

        class TracedLines(original_lines):
            def __init__(self, argv, log, cwd=None):
                if trace_binary:
                    argv = [
                        trace_binary,
                        "-f",
                        "-qq",
                        "-e",
                        "trace=openat",
                        "-o",
                        str(trace),
                        *map(str, argv),
                    ]
                super().__init__(argv, log, cwd)

        p.Lines = TracedLines
        row = dict(
            prefix=index,
            color=color,
            history=history,
            replayed_history=[],
            status="RUNNING",
            game_count=0,
            engine_decision_requests=0,
            answered_engine_decisions=0,
            configuration=dict(
                perform_pre_search=False,
                use_root_data=False,
                max_games=128,
                max_time=1,
                threads=1,
            ),
            binary_sha256=sha(paths["mohex"]),
            runtime_binary_path=str(paths["mohex"]),
            source_failure_receipts=[
                r["sha256"]
                for r in source_diagnosis["failures"]
                if r["history"] == history
            ],
        )
        process = None
        started = time.monotonic()
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        try:
            ref = pyspiel.load_game("hex(board_size=5,swap=False)").new_initial_state()
            deadline = time.monotonic() + 30
            process = p.GTP("MoHex", "hex5", log, deadline)
            for turn, action in enumerate(history):
                if ref.is_terminal() or action not in ref.legal_actions():
                    raise AssetError(
                        "MoHex diagnostic prefix illegal in copied OpenSpiel"
                    )
                ref.apply_action(action)
                process.play(action, 1 if turn % 2 == 0 else -1, deadline)
                row["replayed_history"].append(action)
            if (
                ref.is_terminal()
                or ("black" if ref.current_player() == 0 else "white") != color
            ):
                raise AssetError("MoHex diagnostic player/terminal mismatch")
            action, receipt = process.move(1 if color == "black" else -1, deadline)
            if action is None or action not in ref.legal_actions():
                raise AssetError("MoHex diagnostic did not return a legal placement")
            row.update(
                action=action,
                decision_receipt=receipt,
                answered_engine_decisions=1,
                legal=list(ref.legal_actions()),
                prefix_verified_by="copied OpenSpiel2.0.2",
            )
            code = process.close()
            row["exitcode"] = code
            if code != 0:
                raise AssetError("MoHex diagnostic nonzero exit")
            stderr = log.with_suffix(log.suffix + ".stderr").read_text(errors="replace")
            row["ordinary_uct_completed"] = (
                "Time for PreSearch:" in stderr and "Elapsed Time" in stderr
            )
            if not row["ordinary_uct_completed"]:
                raise AssetError(
                    "No actual ordinary UCT completion evidence in repaired-prefix stderr"
                )
            opened = []
            if trace_binary:
                for line in trace.read_text(errors="replace").splitlines():
                    match = re.search(
                        r'openat\([^,]+, "([^\"]+)".*\)\s*=\s*(\d+)', line
                    )
                    if match:
                        name = match.group(1)
                        if Path(name).name in {
                            Path(x["source_path"]).name
                            for k, x in manifest["runtime"].items()
                            if k.startswith("mohex_data/")
                        }:
                            opened.append(name)
                if len(set(opened)) < 4 or any(
                    not Path(name)
                    .resolve()
                    .is_relative_to(paths["mohex"].parent.resolve())
                    for name in opened
                ):
                    raise AssetError(
                        "MoHex used missing or original-path data during relocated probe"
                    )
            row.update(
                status="IMPLEMENTATION_VERIFIED",
                opened_mohex_data_paths=sorted(set(opened)),
                openat_trace_available=bool(trace_binary),
                path_trace_sha256=sha(trace) if trace.exists() else None,
            )
        except Exception as error:
            row.update(
                status="FAILED", error=repr(error), traceback=traceback.format_exc()
            )
        finally:
            p.Lines = original_lines
            for live in tuple(p.LIVE_LINES):
                try:
                    code = live.close(None)
                    row.setdefault("exitcode", code)
                except Exception as error:
                    row.setdefault("close_error", repr(error))
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            if log.exists():
                events = [json.loads(line) for line in log.read_text().splitlines()]
                row["engine_decision_requests"] = sum(
                    event.get("event") == "send"
                    and bool(
                        re.search(r"^\d+ genmove (black|white)$", event.get("line", ""))
                    )
                    for event in events
                )
            row.update(
                wall_seconds=time.monotonic() - started,
                child_process_cpu_seconds=after.ru_utime
                + after.ru_stime
                - before.ru_utime
                - before.ru_stime,
                cpu_scope="MoHex plus optional strace diagnostic process; not scientific game cost",
                log_path=str(log),
                log_sha256=sha(log) if log.exists() else None,
                stderr_sha256=sha(log.with_suffix(log.suffix + ".stderr"))
                if log.with_suffix(log.suffix + ".stderr").exists()
                else None,
            )
            rows.append(row)
    result = dict(
        schema="origin154_mohex_repair_diagnostic/v1",
        status="IMPLEMENTATION_VERIFIED"
        if all(x["status"] == "IMPLEMENTATION_VERIFIED" for x in rows)
        else "FAILED",
        snapshot_manifest_sha256=sha(run_dir / MANIFEST_REL),
        code_sha256=sha(__file__),
        helper_sha256=HELPER_SHA,
        source_diagnosis_sha256=sha(
            Path(root)
            / "docs/research/quartz_origin154_cpu_memory_20261205/MOHEX154_DIAGNOSIS.json"
        ),
        pyspiel_path=str(paths["pyspiel"]),
        pyspiel_sha256=sha(paths["pyspiel"]),
        planned_engine_decision_requests=2,
        actual_engine_decision_requests=sum(
            row["engine_decision_requests"] for row in rows
        ),
        answered_engine_decisions=sum(row["answered_engine_decisions"] for row in rows),
        new_games=0,
        new_native_searches=0,
        rows=rows,
        scope="Exact failed board/history prefixes replayed in fresh repaired processes; original153 failed results unchanged",
    )
    write_once(output_dir / "DIAGNOSTIC.json", result)
    return result, output_dir / "DIAGNOSTIC.json"


def probe_runtime154(root, run_dir, output_dir=None, ambient_python=None):
    """Bounded copied-runtime check; call from a fresh interpreter after restore.

    Seven one-decision routes plus two MoHex prefix decisions. Native operations
    are rules/replay only. No WDL, games, training or native search is credited.
    """
    root, run_dir = Path(root).resolve(), Path(run_dir).resolve()
    if output_dir is None:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        output_dir = run_dir / "external154/diagnostics" / ("runtime-" + stamp)
    output_dir = Path(output_dir)
    if (output_dir / "RUNTIME_PROBE154.json").exists():
        raise AssetError(
            "runtime diagnostic attempt already receipted; use a new output directory"
        )
    p, manifest, paths = configured_protocols(
        root, run_dir, output_dir, ambient_python=ambient_python
    )
    pyspiel = load_runtime_pyspiel(paths)
    p.BIN = run_dir / "mcts_demo154"
    if not p.BIN.is_file() or not os.access(p.BIN, os.X_OK):
        raise AssetError("restored native rule binary is missing or non-executable")
    opening_entry = manifest["frozen_inputs"]["opening_plan152"]
    opening_path = below(run_dir, opening_entry["relative_to_run"])
    expected = manifest["source_to_snapshot"][opening_entry["source_path"]]["sha256"]
    if sha(opening_path) != expected:
        raise AssetError("copied opening fixture changed")
    openings = read(opening_path)
    routes = [
        ("Stockfish", "chess"),
        ("GNU Go", "go5_cn"),
        ("Rapfi", "gomoku9"),
        ("Pons", "gravity_connect4"),
        ("OpenSpiel", "tictactoe"),
        ("NN7_X1_policy", "gomoku7"),
        ("Rapfi_NNUE_policy", "rapfi15"),
    ]
    rows = []
    for engine, lane in routes:
        deadline = time.monotonic() + 60
        log = output_dir / (engine.replace(" ", "_") + ".jsonl")
        nlog = output_dir / (engine.replace(" ", "_") + ".native.jsonl")
        if log.exists() or nlog.exists():
            raise AssetError("runtime diagnostic partial attempt retained")
        native = opponent = None
        row = dict(
            engine=engine,
            lane=lane,
            status="RUNNING",
            new_games=0,
            new_native_searches=0,
            engine_decision_attempts=0,
            answered_engine_decisions=0,
            logs=[],
        )
        try:
            native = p.Native(nlog)
            first = native.open(lane, [], deadline)
            fen = first.get("metadata", {}).get("fen")
            wires = []
            history = openings["openings"][lane]
            for action in history:
                wires.append(p.typed(native.state, move_id=action)["wire"])
                native.step(action, deadline)
            state = native.state
            expected_state = openings["opening_evidence"][lane]["state"]
            for key in (
                "config",
                "history",
                "history_digest",
                "current_player",
                "legal",
                "terminal",
                "n_actions",
            ):
                if state.get(key) != expected_state.get(key):
                    raise AssetError(
                        "restored rule/opening mismatch: " + lane + "/" + key
                    )
            if engine == "Stockfish":
                opponent = p.Fish(lane, fen, log, deadline)
                opponent.moves = wires
            elif engine == "GNU Go":
                opponent = p.GTP(engine, lane, log, deadline)
                for turn, action in enumerate(history):
                    opponent.play(action, 1 if turn % 2 == 0 else -1, deadline)
            elif engine == "Rapfi":
                opponent = p.Rapfi(lane, log, deadline)
            elif engine == "NN7_X1_policy":
                opponent = p.NN7Policy(log, deadline)
            elif engine == "Rapfi_NNUE_policy":
                opponent = p.NNUEPolicy(log, deadline)
            row["engine_decision_attempts"] = 1
            if engine == "Stockfish":
                wire, receipt = opponent.move(deadline)
                action = p.typed(state, wire=wire)["move_id"]
            elif engine == "GNU Go":
                action, receipt = opponent.move(state["current_player"], deadline)
            elif engine == "Rapfi":
                action, receipt = opponent.move(history, deadline)
            elif engine == "Pons":
                action, receipt = p.pons_move(history, deadline, log)
            elif engine == "OpenSpiel":
                ref = pyspiel.load_game("tic_tac_toe").new_initial_state()
                for action in history:
                    ref.apply_action(action)
                p.check_referee(ref, state)
                action, receipt = p.ttt_best(ref)
                write_once(
                    output_dir / "OpenSpiel.decision.json",
                    dict(action=action, receipt=receipt),
                )
            else:
                action, receipt = opponent.move(state, deadline)
            if action is None:
                raise AssetError(
                    "runtime smoke requires a legal action, not resignation"
                )
            descriptor = p.typed(state, move_id=action)
            row.update(
                answered_engine_decisions=1,
                action=descriptor,
                receipt=receipt,
                status="IMPLEMENTATION_VERIFIED",
                native_history_digest=state["history_digest"],
                external_search_count=0
                if engine in ("NN7_X1_policy", "Rapfi_NNUE_policy")
                else 1,
                external_policy_inferences=1
                if engine in ("NN7_X1_policy", "Rapfi_NNUE_policy")
                else 0,
            )
        except Exception as error:
            row.update(
                status="FAILED", error=repr(error), traceback=traceback.format_exc()
            )
        finally:
            if opponent is not None:
                try:
                    row["external_exitcode"] = opponent.close()
                    if row["external_exitcode"] != 0:
                        row.update(
                            status="FAILED", close_failure="opponent nonzero exit"
                        )
                except Exception as error:
                    row.update(status="FAILED", external_close_error=repr(error))
            elif engine == "Pons" and row.get("receipt"):
                row["external_exitcode"] = row["receipt"]["raw"]["returncode"]
                if row["external_exitcode"] != 0:
                    row.update(status="FAILED", close_failure="solver nonzero exit")
            elif engine == "OpenSpiel":
                row["external_process_scope"] = (
                    "in-process copied extension; no external process exit"
                )
            if native is not None:
                row["new_native_searches"] = sum(
                    x["cmd"] == "search" for x in native.operations
                )
                try:
                    native.close()
                    row["native_exitcode"] = native.p.p.returncode
                    if row["native_exitcode"] != 0:
                        row.update(
                            status="FAILED",
                            close_failure="native rules process nonzero exit",
                        )
                except Exception as error:
                    row.update(status="FAILED", native_close_error=repr(error))
            for live in tuple(p.LIVE_LINES):
                try:
                    code = live.close(None)
                except Exception as error:
                    code = repr(error)
                row.setdefault("constructor_cleanup", []).append(
                    dict(argv=live.argv, exitcode=code)
                )
            for path in (
                log,
                log.with_suffix(log.suffix + ".stderr"),
                nlog,
                nlog.with_suffix(nlog.suffix + ".stderr"),
            ):
                if path.exists():
                    row["logs"].append(dict(path=str(path), sha256=sha(path)))
            rows.append(row)
    mohex, path = diagnose_mohex154(root, run_dir, output_dir / "mohex")
    rows.append(
        dict(
            engine="MoHex",
            lane="hex5",
            status=mohex["status"],
            new_games=0,
            new_native_searches=0,
            engine_decision_attempts=mohex["actual_engine_decision_requests"],
            answered_engine_decisions=mohex["answered_engine_decisions"],
            external_search_count=mohex["answered_engine_decisions"],
            external_policy_inferences=0,
            diagnostic_path=str(path),
            diagnostic_sha256=sha(path),
            exitcodes=[row.get("exitcode") for row in mohex["rows"]],
            ordinary_uct_completed=all(
                row.get("ordinary_uct_completed") is True for row in mohex["rows"]
            ),
        )
    )
    versions = subprocess.check_output(
        [
            str(ambient_python or sys.executable),
            "-c",
            'import importlib.metadata,json,sys;print(json.dumps({"python":sys.version,"executable":sys.executable,"torch":importlib.metadata.version("torch"),"numpy":importlib.metadata.version("numpy")}))',
        ],
        cwd=root,
        env=clean_environment(),
        text=True,
        timeout=20,
    )
    result = dict(
        schema="origin154_relocated_external_runtime_probe/v1",
        status="IMPLEMENTATION_VERIFIED"
        if all(x["status"] == "IMPLEMENTATION_VERIFIED" for x in rows)
        else "FAILED",
        restored_repo=str(root),
        restored_run=str(run_dir),
        runtime_root=str(run_dir / RUNTIME_REL),
        route_count=len(rows),
        new_games=0,
        new_native_searches=sum(x["new_native_searches"] for x in rows),
        actual_engine_decision_attempts=sum(
            x["engine_decision_attempts"] for x in rows
        ),
        answered_engine_decisions=sum(x["answered_engine_decisions"] for x in rows),
        asset_manifest_sha256=sha(run_dir / MANIFEST_REL),
        code_sha256=sha(__file__),
        helper_sha256=HELPER_SHA,
        native_rule_binary_sha256=sha(p.BIN),
        pyspiel_path=str(paths["pyspiel"]),
        pyspiel_sha256=sha(paths["pyspiel"]),
        runtime_paths={key: str(path) for key, path in paths.items()},
        ambient_runtime=json.loads(versions),
        scope="Copied Git helpers, native rule binary and RUN engine/model/data inputs; ordinary OS shared libraries and declared CPython/Torch/NumPy environment remain ambient. No full environment restoration claim.",
        rows=rows,
    )
    if result["new_native_searches"] != 0:
        raise AssetError("runtime probe unexpectedly searched native tree")
    write_once(output_dir / "RUNTIME_PROBE154.json", result)
    return dict(
        status=result["status"],
        route_count=len(rows),
        new_games=0,
        new_native_searches=0,
        actual_engine_decision_attempts=result["actual_engine_decision_attempts"],
        answered_engine_decisions=result["answered_engine_decisions"],
        path=str(output_dir / "RUNTIME_PROBE154.json"),
        sha256=sha(output_dir / "RUNTIME_PROBE154.json"),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for flag in ("snapshot", "materialize", "verify", "diagnose-mohex"):
        group.add_argument("--" + flag, action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--docs-dir", type=Path, default=D)
    parser.add_argument("--runtime-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.snapshot:
        m = snapshot_assets154(args.root, args.run_dir, args.docs_dir)
        print(json.dumps(m["totals"]), flush=True)
    elif args.materialize:
        m = read(args.run_dir / MANIFEST_REL)
        r = materialize_runtime154(args.run_dir, m, args.runtime_dir)
        print(
            json.dumps(
                dict(
                    runtime_root=r["runtime_root"],
                    paths=len(r["entries"]),
                    symlinks_created=0,
                )
            ),
            flush=True,
        )
    elif args.verify:
        m = read(args.run_dir / MANIFEST_REL)
        r = verify_snapshot(args.run_dir, m)
        _, paths = runtime_paths(args.run_dir, args.runtime_dir)
        print(json.dumps(dict(**r, runtime_paths=len(paths))), flush=True)
    else:
        r, path = diagnose_mohex154(
            args.root, args.run_dir, args.output_dir, args.runtime_dir
        )
        print(
            json.dumps(
                dict(status=r["status"], path=str(path), sha256=sha(path), new_games=0)
            ),
            flush=True,
        )
        if r["status"] != "IMPLEMENTATION_VERIFIED":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
