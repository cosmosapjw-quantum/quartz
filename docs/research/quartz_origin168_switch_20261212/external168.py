"""External diagnostics only. Run with the Quartz GPU Python 3.12 interpreter.

Use immutable Origin159 test roots and frozen native V5-EB N32 decisions.
No external predictions enter training, controller adaptation or deployment gates.
"""

import argparse
from contextlib import closing, nullcontext
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

CELLS = {
    "open_spiel": ("tictactoe", "othello8"),
    "pons": ("gravity_connect4",),
    "stockfish": ("chess", "chess960"),
    "gnugo": ("go9_jp", "go9_cn", "go13_jp", "go13_cn", "go19_jp", "go19_cn"),
    "mohex": ("hex5",),
    "rapfi_search": ("gomoku9", "gomoku15_std", "gomoku15_renju", "gomoku15_free"),
    "rapfi_nnue": ("rapfi15", "gomoku15_free"),
    "nn7": ("gomoku7",),
}


def adapter(ext, engine, lane):
    if engine == "stockfish":
        return closing(ext.StockfishEngine(chess960=lane == "chess960"))
    if engine == "gnugo":
        size = int(lane[2:].split("_")[0])
        rule = "--chinese-rules" if lane.endswith("_cn") else "--japanese-rules"
        return closing(ext.GtpEngine(engine, size, rule))
    if engine == "mohex":
        return closing(ext.GtpEngine(engine, 5))
    if engine == "rapfi_search":
        rule = {"gomoku15_std": 1, "gomoku15_renju": 4}.get(lane, 0)
        return closing(ext.RapfiSearchEngine(9 if lane == "gomoku9" else 15, rule))
    if engine == "rapfi_nnue":
        return closing(ext.RapfiNnueEval())
    if engine == "nn7":
        return closing(ext.Nn7Process())
    return nullcontext()


def compare(ext, native, lane, engine, proxy, row, seed):
    hist = row["history"]
    if engine == "stockfish":
        state = native.open(lane, [], features=False)
        fen = state["metadata"]["fen"]
        moves = []
        for mv in hist:
            moves.append(next(m["wire"] for m in state["legal"] if m["move_id"] == mv))
            state = native.step(mv)
    else:
        state = native.open(lane, hist, features=False)
    legal = {m["move_id"] for m in state["legal"]}
    if not legal or state["terminal"]:
        raise ValueError("expected nonterminal test root")
    chosen = int(
        native.fixed(str(ext.E.frozen_model(lane)), 32, seed)["chosen"]["move_id"]
    )
    native.forget()
    if chosen not in legal:
        raise ValueError("native action illegal")
    rec = dict(
        root=row["id"], history=hist, native=chosen, seed=seed, n_legal=len(legal)
    )
    if engine in ("open_spiel", "pons"):
        fn = ext.pons_batch if engine == "pons" else ext.ttt_oracle_batch
        score, opt, values = fn([hist])[0]
        allowed = (
            {i for i, v in enumerate(values) if v != -1000}
            if engine == "pons"
            else set(values)
        )
        if allowed != legal:
            raise ValueError("exact legal-set mismatch")

        def sign(v):
            return (v > 0) - (v < 0)

        return dict(
            rec,
            optimal=sorted(opt),
            legal=True,
            agreement=chosen in opt,
            wdl_regret=sign(score) - sign(values[chosen]),
        )
    if engine == "stockfish":
        best = proxy.bestmove(fen, moves, nodes=512)
        rec["uci"] = best
        reply = next((m["move_id"] for m in state["legal"] if m["wire"] == best), None)
    elif engine in ("mohex", "gnugo"):
        proxy.reset_history(hist)
        side = "black" if state["current_player"] == 1 else "white"
        raw = proxy.cmd("genmove " + side)
        rec["gtp"] = raw
        if raw.lower() == "resign":
            return dict(rec, resignation=True, legal=None, agreement=None)
        reply = ext.parse_go_coord(raw, proxy.n, engine != "mohex")
    elif engine == "rapfi_search":
        reply = proxy.move(hist)
    elif engine == "nn7":
        answer = proxy.eval_one(hist)
        reply = int(answer["best"])
        rec["value"] = answer["val"]
    elif engine == "rapfi_nnue":
        reply, _, rec["value"] = proxy.evaluate(hist)
    else:
        raise ValueError(engine)
    return dict(
        rec,
        external=reply,
        legal=reply in legal,
        agreement=reply == chosen if reply in legal else None,
    )


def othello(ext, binary, count):
    sys.path.insert(0, str(ext.OPENSPIEL_SITE))
    import pyspiel

    game = pyspiel.load_game("othello")
    proc = subprocess.run(
        [binary, "--coevol166", "othello_verify", str(count)],
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    records = []
    for line in proc.stdout.splitlines():
        row = json.loads(line)
        state = game.new_initial_state()
        for mv, legal in zip(row["moves"], row["legal_trace"], strict=True):
            if sorted(state.legal_actions()) != legal or mv not in legal:
                raise ValueError("Othello legal-set mismatch")
            state.apply_action(mv)
        if not state.is_terminal() or state.returns()[0] != row["outcome_p1"]:
            raise ValueError("Othello terminal mismatch")
        records.append(
            dict(plies=len(row["moves"]), legal=True, result=row["outcome_p1"])
        )
    if len(records) != count:
        raise ValueError("unexpected number of Othello games")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--roots", type=int, default=2)
    parser.add_argument("--binary", type=Path)
    args = parser.parse_args()
    if args.roots < 1 or not __debug__:
        parser.error("positive root count and Python assertions required")
    root = args.repo.resolve()
    sys.path.insert(
        0, str(root / "docs/research/quartz_origin165_abinitio_komi_v5eb_20261208")
    )
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    import external_hetero165 as ext

    e = ext.E
    binary = (
        args.binary
        or root.parent
        / "quartz_origin166_coevol_arch_run_20261208/native166/mcts_demo166"
    )
    binding = e.bind_binary(
        binary, kernel="transposed", extra_env={"QUARTZ165_V5_EB": "1"}
    )
    e.protocol_log("lifetime")
    cells = []
    with tempfile.TemporaryDirectory(prefix="qz168_external_") as directory:
        work = Path(directory)
        # MoHex writes default.log in its working directory. Keep runtime files immutable.
        for source in ext.RT.iterdir():
            if source.name == "mohex":
                shutil.copytree(
                    source, work / source.name, ignore=shutil.ignore_patterns("*.log")
                )
            else:
                (work / source.name).symlink_to(source, target_is_directory=True)
        ext.RT = work
        with closing(e.Native(work / "native.jsonl", timeout=20)) as native:
            for engine, lanes in CELLS.items():
                for lane in lanes:
                    started = time.monotonic()
                    cell = dict(engine=engine, lane=lane, rows=[])
                    cells.append(cell)
                    try:
                        if lane == "othello8":
                            cell["metric"] = "rules_parity"
                            cell["rows"] = othello(ext, binary, args.roots)
                        else:
                            cell["metric"] = (
                                "optimal_move"
                                if engine in ("open_spiel", "pons")
                                else "top1_agreement"
                            )
                            source = e.OUT159 / "data" / lane / "test.rows.json.gz"
                            cell["source_sha256"] = e.sha(source)
                            cell["model_sha256"] = e.sha(e.frozen_model(lane))
                            with gzip.open(source, "rt") as f:
                                rows = json.load(f)
                            with adapter(ext, engine, lane) as proxy:
                                for i, row in enumerate(rows[: args.roots]):
                                    cell["rows"].append(
                                        compare(
                                            ext,
                                            native,
                                            lane,
                                            engine,
                                            proxy,
                                            row,
                                            168000 + i,
                                        )
                                    )
                        if len(cell["rows"]) != args.roots:
                            raise ValueError("test panel too small")
                    except Exception as exc:
                        cell["error"] = f"{type(exc).__name__}: {exc}"
                    cell["wall_s"] = time.monotonic() - started
                    cell["valid"] = sum(r["legal"] is True for r in cell["rows"])
                    print(
                        engine, lane, cell["valid"], cell.get("error", ""), flush=True
                    )
    result = dict(
        schema="external168/v1",
        diagnostic_only=True,
        teacher_targets=False,
        comparison="frozen evaluator, native V5-EB N32 vs external probes; Othello rules only",
        native=binding,
        adapter_sha256=e.sha(ext.__file__),
        producer_sha256=e.sha(__file__),
        requested_roots_per_cell=args.roots,
        cells=cells,
        engines_used=sorted({c["engine"] for c in cells if c["valid"]}),
        valid=sum(c["valid"] for c in cells),
        errors=sum("error" in c for c in cells),
        illegal=sum(r["legal"] is False for c in cells for r in c["rows"]),
    )
    e.write(args.out, result)
    if result["errors"] or result["illegal"] or any(c["valid"] == 0 for c in cells):
        sys.exit(1)


if __name__ == "__main__":
    main()
