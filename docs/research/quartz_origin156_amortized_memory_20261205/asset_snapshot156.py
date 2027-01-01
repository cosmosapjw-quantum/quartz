#!/usr/bin/env python3
"""Origin156 immutable-asset adoption and bounded copied-runtime probes.

The exact154 asset manifest is inherited without rewriting its provenance.
Only verified CAS files are hardlinked; executable runtime files are copies.
"""

from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import time
import traceback

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin156_amortized_memory_run_20261205"
PARENT_RUN = ROOT.parent / "quartz_origin155_causal_memory_run_20261205"
PARENT_REL = Path("docs/research/quartz_origin154_cpu_memory_20261205")
ASSET_SOURCE_SHA = "9cc5cc523ab4748258e781895418ec3e93459ee51b576fcbfd56cac5a0a40eca"
HELPER_SHA = "b7a21c9da0b5fa50f8ae1bd45bf0b41d8299f5a31be093daef427df49946af19"
MANIFEST_REL = Path("external_assets/ASSET_BACKUP154.json")
RUNTIME_REL = Path("external_assets/runtime")


class AssetError(RuntimeError):
    pass


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_once(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise AssetError("existing156 receipt differs: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("x") as f:
        f.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    os.replace(partial, path)


def inherited(root=ROOT):
    path = Path(root) / PARENT_REL / "asset_snapshot154.py"
    if path.is_symlink() or not path.resolve().is_relative_to(Path(root).resolve()):
        raise AssetError("immutable154 resolver escapes supplied repository")
    if sha(path) != ASSET_SOURCE_SHA:
        raise AssetError("immutable154 asset resolver changed")
    spec = importlib.util.spec_from_file_location(
        "_assets156_inherited_" + str(time.monotonic_ns()), path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    previous_clean = module.clean_environment

    def clean156():
        environment = previous_clean()
        for key in list(environment):
            if key.startswith(("QUARTZ155_", "QUARTZ156_")):
                environment.pop(key)
        return environment

    module.clean_environment = clean156
    return module


def runtime_paths(run_dir=RUN, runtime_dir=None, root=ROOT):
    manifest, paths = inherited(root).runtime_paths(run_dir, runtime_dir)
    validate_runtime_locations(run_dir, paths)
    return manifest, paths


def validate_runtime_locations(run_dir, paths):
    anchor = Path(run_dir).resolve()
    for key, path in paths.items():
        path = Path(path)
        if (
            not path.is_absolute()
            or not path.resolve().is_relative_to(anchor)
            or path.is_symlink()
        ):
            raise AssetError(
                "runtime input escapes restored RUN or is a symlink: " + key
            )


def configured_protocols(
    root, run_dir, output_dir, runtime_dir=None, ambient_python=None
):
    helper = inherited(root)
    source = Path(root) / helper.HELPER_REL
    if source.is_symlink() or not source.resolve().is_relative_to(Path(root).resolve()):
        raise AssetError("immutable152 protocol escapes supplied repository")
    p, manifest, paths = helper.configured_protocols(
        root, run_dir, output_dir, runtime_dir, ambient_python
    )
    validate_runtime_locations(run_dir, paths)
    return p, manifest, paths


def load_runtime_pyspiel(paths):
    directory = paths["pyspiel"].parent.resolve()
    sys.path.insert(0, str(directory))
    import pyspiel

    if Path(pyspiel.__file__).resolve() != paths["pyspiel"].resolve():
        raise AssetError("pyspiel came from an undeclared path")
    return pyspiel


def adopt_assets(root=ROOT, run_dir=RUN, parent_run=PARENT_RUN, docs_dir=D):
    root, run_dir, parent_run, docs_dir = map(
        Path, (root, run_dir, parent_run, docs_dir)
    )
    helper = inherited(root)
    source_manifest = parent_run / MANIFEST_REL
    declared_manifest = root / PARENT_REL / "ASSET_BACKUP154.json"
    if sha(source_manifest) != sha(declared_manifest):
        raise AssetError("parent155 copied154 manifest identities differ")
    manifest = read(source_manifest)
    target_manifest = run_dir / MANIFEST_REL
    target_manifest.parent.mkdir(parents=True, exist_ok=True)
    if target_manifest.exists():
        if sha(target_manifest) != sha(source_manifest):
            raise AssetError("156 inherited manifest bytes differ")
    else:
        shutil.copyfile(source_manifest, target_manifest)
    verified = set()
    linked = []
    for digest, record in manifest["objects"].items():
        source = helper.below(parent_run, record["relative_to_run"])
        target = helper.below(run_dir, record["relative_to_run"])
        if (
            source.is_symlink()
            or not source.is_file()
            or source.stat().st_size != record["bytes"]
            or sha(source) != digest
        ):
            raise AssetError("parent CAS identity mismatch: " + digest)
        if stat.S_IMODE(source.stat().st_mode) != 0o444:
            raise AssetError("parent CAS is not immutable-mode444")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            os.link(source, target)
        if (
            target.is_symlink()
            or target.stat().st_size != record["bytes"]
            or sha(target) != digest
            or stat.S_IMODE(target.stat().st_mode) != 0o444
        ):
            raise AssetError("adopted CAS verification failed: " + digest)
        verified.add(digest)
        linked.append(
            dict(
                sha256=digest,
                bytes=record["bytes"],
                relative_to_run=record["relative_to_run"],
                inode_shared_with_parent=source.stat().st_dev == target.stat().st_dev
                and source.stat().st_ino == target.stat().st_ino,
            )
        )
    checked = helper.verify_snapshot(run_dir, manifest)
    materialized = helper.materialize_runtime154(run_dir, manifest)
    _, paths = helper.runtime_paths(run_dir)
    runtime = {}
    for key, path in paths.items():
        spec = manifest["runtime"][key]
        obj = manifest["source_to_snapshot"][spec["source_path"]]
        source = helper.below(run_dir, obj["snapshot_relative_to_run"])
        if (
            path.stat().st_dev == source.stat().st_dev
            and path.stat().st_ino == source.stat().st_ino
        ):
            raise AssetError("runtime executable/data unexpectedly shares CAS inode")
        runtime[key] = dict(
            relative_to_run=str(path.relative_to(run_dir)),
            sha256=sha(path),
            bytes=path.stat().st_size,
            mode=stat.S_IMODE(path.stat().st_mode),
            regular_file=True,
        )
    result = dict(
        schema="origin156_inherited_asset_materialization/v1",
        status="IMPLEMENTATION_VERIFIED",
        parent_head="33dab1ff1a06b162fdb64c5401159fb22ff58026",
        inherited_manifest_sha256=sha(target_manifest),
        inherited_manifest_relative_to_run=str(MANIFEST_REL),
        inherited_resolver_sha256=ASSET_SOURCE_SHA,
        materializer_sha256=sha(__file__),
        source_paths=checked["source_paths"],
        unique_objects=len(verified),
        unique_object_bytes=sum(x["bytes"] for x in linked),
        runtime_paths=len(paths),
        required_named_inputs=len(manifest["required_named_inputs"]),
        frozen_inputs=len(manifest["frozen_inputs"]),
        mohex_share_files=manifest["mohex_share_files"],
        cas=linked,
        runtime=runtime,
        new_games=0,
        new_native_searches=0,
        new_fits=0,
        scope="Byte-identical154 manifest and immutable object adoption; regular runtime copies with original modes; source paths are provenance only",
        ambient_dependencies="compatible CPU ISA, ordinary OS shared libraries, declared CPython3.12/Torch/NumPy environment",
    )
    source_copy = (
        run_dir / "external_assets/materializer_sources" / (sha(__file__) + ".py")
    )
    source_copy.parent.mkdir(parents=True, exist_ok=True)
    if not source_copy.exists():
        shutil.copyfile(__file__, source_copy)
    if sha(source_copy) != sha(__file__):
        raise AssetError("materializer source preservation failed")
    result["materializer_source_relative_to_run"] = str(
        source_copy.relative_to(run_dir)
    )
    write_once(docs_dir / "ASSET_MATERIALIZATION156.json", result)
    write_once(run_dir / "external_assets/ASSET_MATERIALIZATION156.json", result)
    return result


def probe_original_assets156(root=ROOT, run_dir=RUN, output_dir=None):
    """Read-only observation of exact historical absolute source paths, not runtime fallback."""
    root, run_dir = Path(root).resolve(), Path(run_dir).resolve()
    inherited(root)  # Check exact154 resolver source without rewriting it.
    source = run_dir / MANIFEST_REL
    declared = root / PARENT_REL / "ASSET_BACKUP154.json"
    if sha(source) != sha(declared):
        raise AssetError("156 current-probe manifest identity mismatch")
    manifest = read(source)
    rows = []
    for original, expected in sorted(manifest["source_to_snapshot"].items()):
        path = Path(original)
        row = dict(
            source_path=original,
            expected_sha256=expected["sha256"],
            expected_bytes=expected["bytes"],
        )
        try:
            if not path.is_absolute():
                raise AssetError("manifest source is not absolute")
            before = path.stat()
            if not stat.S_ISREG(before.st_mode):
                raise AssetError("source is not a regular referent")
            observed = sha(path)
            after = path.stat()
            identity = lambda s: (
                s.st_dev,
                s.st_ino,
                s.st_size,
                s.st_mtime_ns,
                s.st_ctime_ns,
            )
            if identity(before) != identity(after):
                raise AssetError("absolute source changed during probe")
            match = (
                observed == expected["sha256"] and after.st_size == expected["bytes"]
            )
            row.update(
                status="MATCH" if match else "CHANGED",
                sha256=observed,
                bytes=after.st_size,
                absolute_resolved_path=str(path.resolve()),
                is_symlink=path.is_symlink(),
                symlink_target=os.readlink(path) if path.is_symlink() else None,
                mode=oct(stat.S_IMODE(after.st_mode)),
            )
        except Exception as error:
            row.update(status="UNAVAILABLE", error=repr(error))
        rows.append(row)
    if output_dir is None:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        output_dir = run_dir / "external156/diagnostics" / ("absolute-assets-" + stamp)
    output = Path(output_dir) / "ABSOLUTE_ASSET_PROBE156.json"
    result = dict(
        schema="origin156_current_absolute_asset_probe/v1",
        status="ALL_MATCH"
        if all(r["status"] == "MATCH" for r in rows)
        else "CHANGED_OR_UNAVAILABLE",
        root=str(root),
        run_dir=str(run_dir),
        asset_manifest_sha256=sha(source),
        source_sha256=sha(__file__),
        source_paths=len(rows),
        required_named_inputs=len(manifest["required_named_inputs"]),
        matched=sum(r["status"] == "MATCH" for r in rows),
        changed=sum(r["status"] == "CHANGED" for r in rows),
        unavailable=sum(r["status"] == "UNAVAILABLE" for r in rows),
        new_games=0,
        new_native_searches=0,
        new_fits=0,
        diagnostic_only=True,
        runtime_fallback_to_original_paths=False,
        scope="Current absolute-path byte availability only; changed/missing originals do not substitute frozen copied runtime inputs.",
        rows=rows,
    )
    write_once(output, result)
    return {k: v for k, v in result.items() if k != "rows"} | dict(
        path=str(output), sha256=sha(output)
    )


def probe_runtime156(root, run_dir, output_dir=None, ambient_python=None):
    """Bounded copied-runtime check; call from a fresh interpreter after restore.

    Seven one-decision routes plus two MoHex prefix decisions. Native operations
    are rules/replay only. No WDL, games, training or native search is credited.
    """
    root, run_dir = Path(root).resolve(), Path(run_dir).resolve()
    if output_dir is None:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        output_dir = run_dir / "external156/diagnostics" / ("runtime-" + stamp)
    output_dir = Path(output_dir)
    if (output_dir / "RUNTIME_PROBE156.json").exists():
        raise AssetError(
            "runtime diagnostic attempt already receipted; use a new output directory"
        )
    p, manifest, paths = configured_protocols(
        root, run_dir, output_dir, ambient_python=ambient_python
    )
    pyspiel = load_runtime_pyspiel(paths)
    p.BIN = run_dir / "mcts_demo156"
    if not p.BIN.is_file() or not os.access(p.BIN, os.X_OK):
        raise AssetError("restored native rule binary is missing or non-executable")
    panel_path = run_dir / "learning156/PANEL156.json"
    validate_runtime_locations(
        run_dir, {"native_rule_binary": p.BIN, "panel156": panel_path}
    )
    panel = read(panel_path)
    openings = {"openings": {}, "opening_evidence": {}}
    for lane, item in panel["lanes"].items():
        fixture = item["splits"]["play"][0]
        if fixture.get("initial_options", {}) != {}:
            raise AssetError("runtime probe requires the frozen default-origin opening")
        openings["openings"][lane] = fixture["history"]
        openings["opening_evidence"][lane] = fixture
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
    mohex, path = inherited(root).diagnose_mohex154(root, run_dir, output_dir / "mohex")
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
        env=inherited(root).clean_environment(),
        text=True,
        timeout=20,
    )
    result = dict(
        schema="origin156_relocated_external_runtime_probe/v1",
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
        panel_sha256=sha(panel_path),
        opening_source="fresh156 play[0] except retained MoHex failed-prefix regression fixtures",
        inherited_asset_resolver_sha256=ASSET_SOURCE_SHA,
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
    write_once(output_dir / "RUNTIME_PROBE156.json", result)
    return dict(
        status=result["status"],
        route_count=len(rows),
        new_games=0,
        new_native_searches=0,
        actual_engine_decision_attempts=result["actual_engine_decision_attempts"],
        answered_engine_decisions=result["answered_engine_decisions"],
        path=str(output_dir / "RUNTIME_PROBE156.json"),
        sha256=sha(output_dir / "RUNTIME_PROBE156.json"),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adopt", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--probe-original", action="store_true")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--run-dir", type=Path, default=RUN)
    ap.add_argument("--parent-run", type=Path, default=PARENT_RUN)
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--ambient-python")
    args = ap.parse_args()
    if sum((args.adopt, args.probe, args.probe_original)) != 1:
        ap.error("select exactly one of --adopt, --probe or --probe-original")
    if args.probe_original:
        print(
            json.dumps(
                probe_original_assets156(args.root, args.run_dir, args.output_dir)
            ),
            flush=True,
        )
        return
    if args.adopt:
        result = adopt_assets(args.root, args.run_dir, args.parent_run)
        print(
            json.dumps(
                {k: v for k, v in result.items() if k not in ("cas", "runtime")}
            ),
            flush=True,
        )
    else:
        result = probe_runtime156(
            args.root, args.run_dir, args.output_dir, args.ambient_python
        )
        print(json.dumps(result), flush=True)
        if result["status"] != "IMPLEMENTATION_VERIFIED":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
