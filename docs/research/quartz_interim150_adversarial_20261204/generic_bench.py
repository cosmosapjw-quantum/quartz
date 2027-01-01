"""Frozen interim benchmark glue. No search/rule/learner implementation changes.

Existing search_nn is used because generic sessions neither serialize terminal
WDL nor run the Gomoku7 root-certificate entry. Existing local GameAdapters
referee board games; Chess uses existing native chess_state/chess_apply.
Go snapshot requests cannot transport full repetition history. Omok/Renju
local adapters do not implement forbidden-move filtering; moves are supplied
by the native search and checked for local occupancy legality. Results retain
these limitations, including any observed disagreement.
"""

from common import *
import argparse, math, random, struct, traceback
from collections import Counter

os.environ.update(env())
for _key in list(os.environ):
    if _key.startswith(("QUARTZ_CALIBRATION", "QUARTZ_QIPC_")):
        os.environ.pop(_key, None)
os.environ["QUARTZ_DISABLE_QIPC_SHM"] = "1"
sys.path.insert(0, str(OLD))
import numpy as np
import torch
import psutil
from quartz import qipc
from quartz.game_adapters import GomokuGameAdapter, TicTacToeGameAdapter, GoGameAdapter
from quartz.training_catalog import GAME_CONFIGS, SEARCH_RUNTIME_KEYS

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

LANES = [
    "tictactoe",
    "gomoku7",
    "gomoku15_free",
    "gomoku15_std",
    "gomoku15_omok",
    "gomoku15_renju",
    "gomoku15_caro",
    "chess",
    "chess960",
] + [f"go{size}_{rule}" for size in (9, 13, 19) for rule in ("cn", "jp", "kr")]
CAPS = [16, 32]
OPENING_PAIRS = 2
GAME_SECONDS = 60.0
SEED = 15115000
OUT = RUN / "generic"
HASH_MAP = {}
LIMITATIONS = {
    "common": "Tiny frozen finite stress panel; paired colors, two distinct openings; not a promotion or universal superiority test.",
    "session_rejected": "Existing sessions preserve state but lack native terminal/outcome receipts and bypass Gomoku7 root-certificate entry.",
    "go": "Existing local GoGameAdapter referee. search_nn transports board/player/ko/passes/captures, not complete repetition history. Any selected root move rejected by the referee is a protocol failure; interior history mismatch remains a limitation.",
    "gomoku15_omok": "Existing adapter validates occupancy/outcome only; forbidden moves are selected by native rules, not independently reimplemented.",
    "gomoku15_renju": "Existing adapter validates occupancy/outcome and its existing 200-ply terminal limit only; forbidden moves are selected by native rules, not independently reimplemented.",
    "chess": "Native chess_state/chess_apply referee. QIPC dense policy shares one value per native action id; collisions are not divided by typed-move multiplicity as in direct SmallNet. This is an explicit shared transport variant on both sides.",
    "candidate": "Gomoku7 search_nn has full root certificate entry; meta23 on other games is only the existing generic subset, not full C3LI transplantation.",
}


def config(lane, cap, candidate):
    src = GAME_CONFIGS[lane]
    keys = SEARCH_RUNTIME_KEYS | {"tt_enabled", "vl_mode"}
    out = {k: src[k] for k in keys if k in src}
    # Historical A1 anchor overrides, unchanged from controller_sweep.py.
    out.update(
        penalty_mode="GatedRefreshLegacy",
        root_only_shaping=False,
        prior_refresh_rate=0.0,
        n_threads=1,
        batch_size=1,
        batch_timeout_us=0,
        iters=cap,
        game=lane,
        search_profile="quartz" if candidate else "baseline",
    )
    if candidate:
        out["meta_cert"] = 23
    if lane.startswith(("go9_", "go13_", "go19_")):
        rule = {"cn": "chinese", "jp": "japanese", "kr": "korean"}[
            lane.rsplit("_", 1)[1]
        ]
        # Frozen Origin150 SmallNet/native lanes all used komi=7.5.
        out.update(
            go_ruleset=rule,
            go_scoring="area" if rule == "chinese" else "territory",
            go_komi=7.5,
            go_allow_suicide=False,
        )
    if lane == "chess960":
        out["chess960_index"] = 137
    return out


def project(raw):
    raw = np.asarray(raw, dtype=np.float32)
    if not np.isfinite(raw).all():
        raise ValueError("nonfinite native features")
    if raw.size not in HASH_MAP:
        k = np.arange(raw.size, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        k = (k ^ (k >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        k = (k ^ (k >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        k ^= k >> np.uint64(31)
        HASH_MAP[raw.size] = (
            (k % np.uint64(256)).astype(np.int64),
            np.where((k >> np.uint64(63)) == 0, 1.0, -1.0).astype(np.float32),
        )
    idx, signs = HASH_MAP[raw.size]
    y = np.zeros(256, dtype=np.float32)
    np.add.at(y, idx, raw * signs)
    norm = np.sqrt(np.float32(max(float(np.count_nonzero(raw)) / 256.0, 1.0)))
    return y / norm


class FrozenNet(torch.nn.Module):
    def __init__(self, path):
        super().__init__()
        raw = Path(path).read_bytes()
        if raw[:8] != b"QZ139MLP":
            raise ValueError("bad SmallNet magic")
        d, h, self.n = struct.unpack("<III", raw[8:20])
        if (d, h) != (256, 32):
            raise ValueError("unexpected frozen architecture")
        self.hidden = torch.nn.Linear(d, h)
        self.policy = torch.nn.Linear(h, self.n)
        self.value = torch.nn.Linear(h, 1)
        vals = np.frombuffer(raw[20:], dtype="<f4")
        i = 0
        with torch.no_grad():
            for w in (
                self.hidden.weight,
                self.hidden.bias,
                self.policy.weight,
                self.policy.bias,
                self.value.weight,
                self.value.bias,
            ):
                k = w.numel()
                w.copy_(
                    torch.from_numpy(vals[i : i + k].copy().reshape(tuple(w.shape)))
                )
                i += k
        if i != len(vals):
            raise ValueError("SmallNet byte length mismatch")
        self.eval()

    def forward(self, x):
        h = torch.relu(self.hidden(x))
        return torch.softmax(self.policy(h), dim=1), torch.tanh(self.value(h)).reshape(
            -1
        )


class Server:
    def __init__(self, model, stderr_path):
        self.model = model
        self.stderr = Path(stderr_path).open("wb")
        self.proc = subprocess.Popen(
            [str(BIN), "--server"],
            cwd=OLD,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            bufsize=0,
            env=os.environ.copy(),
            preexec_fn=qipc._RUST_PDEATHSIG_PREEXEC,
        )
        self.ps = psutil.Process(self.proc.pid)
        self.rows = self.batches = 0
        self.last_cost = {}
        self.first_eval = None

    def cpu(self):
        try:
            t = self.ps.cpu_times()
            return t.user + t.system
        except psutil.Error:
            return 0.0

    def evaluate(self, reqs):
        for req in reqs:
            if int(req[0]) != self.model.n:
                raise ValueError(f"callback action mismatch {req[0]} != {self.model.n}")
        x = np.stack([project(z[1]) for z in reqs])
        with torch.inference_mode():
            p, v = self.model(torch.from_numpy(x))
        p, v = p.numpy(), v.numpy()
        self.rows += len(reqs)
        self.batches += 1
        if self.first_eval is None and reqs:
            r = reqs[0]
            self.first_eval = dict(
                actions=int(r[0]),
                native_feature_length=len(r[1]),
                native_feature_sha=hashlib.sha256(
                    np.asarray(r[1], dtype="<f4").tobytes()
                ).hexdigest(),
                projected256=x[0].tolist(),
                value=float(v[0]),
                dense_policy_sha=hashlib.sha256(
                    np.asarray(p[0], dtype="<f4").tobytes()
                ).hexdigest(),
                fingerprint=[None if z is None else int(z) for z in r[2:]],
            )
        return p, v

    def request(self, payload, timeout):
        t = time.perf_counter()
        c, s, r, b = time.process_time(), self.cpu(), self.rows, self.batches
        self.first_eval = None
        try:
            qipc.proc_write_json_line(self.proc, payload)
            while True:
                remaining = timeout - (time.perf_counter() - t)
                if remaining <= 0:
                    raise TimeoutError(
                        "fixed game deadline reached during native request"
                    )
                kind, body = qipc.proc_read_message(self.proc, timeout_s=remaining)
                if kind == "json":
                    if body is None:
                        continue
                    if body.get("error") or body.get("status") == "error":
                        raise RuntimeError("native error: " + json.dumps(body))
                    return body.get("result", body)
                if kind == "frame":
                    fkind, buf = qipc.proc_decode_eval_frame(self.proc, *body)
                    if fkind == qipc.QIPC_EVAL_REQ:
                        p, v = self.evaluate([qipc.unpack_qipc_eval_req(buf)])
                        qipc.proc_write_eval_response(
                            self.proc,
                            qipc.QIPC_EVAL_RESP,
                            qipc.pack_qipc_eval_resp(p[0], v[0]),
                        )
                    elif fkind == qipc.QIPC_BATCH_EVAL_REQ:
                        p, v = self.evaluate(qipc.unpack_qipc_batch_eval_req(buf))
                        qipc.proc_write_eval_response(
                            self.proc,
                            qipc.QIPC_BATCH_EVAL_RESP,
                            qipc.pack_qipc_batch_eval_resp(p, v),
                        )
                    else:
                        raise RuntimeError(f"unexpected frame {fkind}")
                else:
                    raise RuntimeError(
                        f"native EOF/invalid frame, returncode={self.proc.poll()}"
                    )
        finally:
            self.last_cost = dict(
                wall_seconds=time.perf_counter() - t,
                python_cpu_seconds=time.process_time() - c,
                server_cpu_seconds=max(0.0, self.cpu() - s),
                physical_nn_rows=self.rows - r,
                physical_nn_batches=self.batches - b,
                first_eval=self.first_eval,
            )

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2)
        self.stderr.close()


def adapter(lane):
    if lane == "tictactoe":
        return TicTacToeGameAdapter()
    if lane == "gomoku7":
        return GomokuGameAdapter(7, 4, variant=lane)
    if lane.startswith("gomoku15"):
        return GomokuGameAdapter(15, 5, variant=lane)
    if lane.startswith(("go9_", "go13_", "go19_")):
        size = int(lane[2:].split("_")[0])
        rule = {"cn": "chinese", "jp": "japanese", "kr": "korean"}[
            lane.rsplit("_", 1)[1]
        ]
        return GoGameAdapter(
            size,
            komi=7.5,
            ruleset=rule,
            scoring="area" if rule == "chinese" else "territory",
        )
    raise ValueError(lane)


def state_payload(g):
    p = dict(board=list(g._board), player=int(g._player))
    if isinstance(g, GoGameAdapter):
        p.update(
            passes=g._passes,
            ko_point=-1 if g._ko_point is None else g._ko_point,
            black_caps=g._black_caps,
            white_caps=g._white_caps,
            go_ruleset=g._ruleset,
            go_scoring=g._scoring,
            go_komi=g._komi,
            go_allow_suicide=g._allow_suicide,
        )
    return p


def chess_payload(z, lane):
    p = dict(game=lane, fen=z["fen"], chess_history_hashes=z["history_hashes"])
    if lane == "chess960":
        p["chess960_index"] = 137
    return p


def jobs():
    return [
        dict(
            id=f"{lane}_{cap}_{pair}_{swap}",
            lane=lane,
            cap=cap,
            pair=pair,
            swap=swap,
            opening_seed=SEED + 100 * i + pair,
            candidate_first=(swap == 0),
        )
        for i, lane in enumerate(LANES)
        for cap in CAPS
        for pair in range(OPENING_PAIRS)
        for swap in (0, 1)
    ]


def plan():
    return dict(
        source=BASE,
        binary=str(BIN),
        binary_sha=sha(BIN),
        script_sha=sha(__file__),
        caps=CAPS,
        pairs=OPENING_PAIRS,
        games=len(jobs()),
        game_seconds=GAME_SECONDS,
        jobs=jobs(),
        candidate="frozen historical A1 shaping + meta_cert23; full Gomoku7, generic subset elsewhere",
        baseline="search_profile baseline; shared PUCT substrate, exact-terminal/root defaults retained",
        evaluator="Origin150 B seed1507 SmallNet bytes, shared on both sides; native encoder -> original signed256 feature hash -> frozen MLP -> dense-action softmax -> server legal masking",
        referees="existing GameAdapters; Chess native chess_state/chess_apply",
        limitations=LIMITATIONS,
        lanes={
            lane: dict(
                model=str(ORUN / "models" / lane / "1507" / "B.bin"),
                model_sha=sha(ORUN / "models" / lane / "1507" / "B.bin"),
                candidate_cfg=config(lane, 16, True),
                baseline_cfg=config(lane, 16, False),
                horizon=256
                if lane.startswith(("go9_", "go13_", "go19_", "chess"))
                else 10
                if lane == "tictactoe"
                else 50
                if lane == "gomoku7"
                else 226,
            )
            for lane in LANES
        },
    )


def play(job):
    lane, cap = job["lane"], job["cap"]
    modelpath = ORUN / "models" / lane / "1507" / "B.bin"
    modelhash = sha(modelpath)
    net = FrozenNet(modelpath)
    logbase = OUT / job["id"]
    ss = {}
    start = time.perf_counter()
    deadline = start + GAME_SECONDS
    rows, opening = [], []
    out = dict(
        job=job,
        source=BASE,
        binary_sha=sha(BIN),
        model=str(modelpath),
        model_sha=modelhash,
        transport_alias_variant=lane.startswith("chess"),
        candidate_scope="full_C3LI" if lane == "gomoku7" else "generic_meta23_subset",
        referee="native_chess"
        if lane.startswith("chess")
        else "existing_local_adapter",
        status="RUNNING",
        candidate_wdl=None,
        moves=rows,
        opening=opening,
    )

    def remaining():
        t = deadline - time.perf_counter()
        if t <= 0:
            raise TimeoutError("fixed per-game 60-second cap")
        return t

    try:
        for side in ("X", "Y"):
            ss[side] = Server(net, str(logbase) + f".{side}.stderr")
        rng = random.Random(job["opening_seed"])
        chess = lane.startswith("chess")
        if chess:
            req = dict(cmd="chess_state", game=lane)
            if lane == "chess960":
                req["chess960_index"] = 137
            state = ss["X"].request(req, remaining())
            for _ in range(4):
                if state["terminal"]:
                    raise ValueError("terminal opening")
                uci = rng.choice(sorted(state["legal_moves"]))
                opening.append(uci)
                state = ss["X"].request(
                    dict(cmd="chess_apply", move_uci=uci, **chess_payload(state, lane)),
                    remaining(),
                )
            horizon = 256
        else:
            g = adapter(lane)
            for _ in range(2 if lane == "tictactoe" else 4):
                if g.is_terminal():
                    raise ValueError("terminal opening")
                a = rng.choice([a for a in g.legal_moves() if a < len(g._board)])
                opening.append(int(a))
                g.apply_move(a)
            horizon = (
                256
                if lane.startswith(("go9_", "go13_", "go19_"))
                else len(g._board) + 1
            )
        out["initial_state"] = chess_payload(state, lane) if chess else state_payload(g)
        out["opening_sha"] = hashlib.sha256(
            json.dumps(out["initial_state"], sort_keys=True).encode()
        ).hexdigest()
        while len(rows) + len(opening) < horizon:
            if chess:
                terminal = bool(state["terminal"])
                first_outcome = float(state["outcome_white"]) if terminal else None
                player = 1 if state["side_to_move"] == "w" else -1
            else:
                terminal = g.is_terminal()
                first_outcome = g.outcome_for_black() if terminal else None
                player = int(g._player)
            if terminal:
                out["status"] = "COMPLETED" if first_outcome is not None else "VOID"
                out["terminal"] = True
                out["candidate_wdl"] = (
                    None
                    if first_outcome is None
                    else first_outcome * (1 if job["candidate_first"] else -1)
                )
                break
            side = "X" if ((player == 1) == job["candidate_first"]) else "Y"
            request = dict(
                cmd="search_nn",
                **config(lane, cap, side == "X"),
                seed=job["opening_seed"] + len(rows),
            )
            request.update(chess_payload(state, lane) if chess else state_payload(g))
            rec = dict(ply=len(opening) + len(rows), side=side, player=player)
            try:
                response = ss[side].request(request, remaining())
            except Exception:
                rec["cost"] = ss[side].last_cost
                rec["search_failed"] = True
                rows.append(rec)
                raise
            rec["cost"] = ss[side].last_cost
            best = int(response.get("best_move", -1))
            rec.update(
                best=best,
                iterations=response.get("iterations"),
                evaluator_calls=response.get("evaluator_calls"),
                stop=response.get("stop_reason"),
                value=response.get("value"),
                meta=response.get("meta"),
                realized_budget=response.get("realized_budget"),
                search_manifest=response.get("search_manifest"),
                policy_sha=hashlib.sha256(
                    json.dumps(response.get("policy"), sort_keys=True).encode()
                ).hexdigest(),
            )
            rec["physical_logical_match"] = (
                rec["evaluator_calls"] == rec["cost"]["physical_nn_rows"]
            )
            rows.append(rec)
            if chess:
                uci = response.get("best_move_uci", "")
                rec["uci"] = uci
                rec["root_action_aliases"] = len(state["legal_actions"]) - len(
                    set(state["legal_actions"])
                )
                if uci not in state["legal_moves"]:
                    raise ValueError(
                        "native chosen UCI not in native referee legal moves"
                    )
                nxt = ss[side].request(
                    dict(cmd="chess_apply", move_uci=uci, **chess_payload(state, lane)),
                    remaining(),
                )
                rec["referee_cost"] = ss[side].last_cost
                if response.get("result_fen") and nxt["fen"] != response["result_fen"]:
                    raise ValueError("native search/chess_apply next-state mismatch")
                state = nxt
            else:
                legal = g.legal_moves()
                rec["referee_legal_count"] = len(legal)
                if best not in legal:
                    raise ValueError(
                        "native chosen action rejected by existing adapter"
                    )
                g.apply_move(best)
        else:
            out["status"] = "CENSORED_HORIZON"
            out["terminal"] = False
        # Account for a terminal state at the last allowed ply before censoring.
        if out["status"] == "CENSORED_HORIZON":
            terminal = state["terminal"] if chess else g.is_terminal()
            if terminal:
                v = state["outcome_white"] if chess else g.outcome_for_black()
                out.update(
                    status="COMPLETED" if v is not None else "VOID",
                    terminal=True,
                    candidate_wdl=None
                    if v is None
                    else v * (1 if job["candidate_first"] else -1),
                )
        out["final_state"] = chess_payload(state, lane) if chess else state_payload(g)
        if not chess and isinstance(g, GoGameAdapter):
            out["referee_history_states"] = len(g._history_hashes)
            out["void"] = g.is_void_result()
    except TimeoutError as exc:
        out.update(status="CENSORED_TIME", error=str(exc), terminal=None)
    except Exception as exc:
        out.update(
            status="PROTOCOL_OR_RUNTIME_FAILURE",
            error=repr(exc),
            traceback=traceback.format_exc(),
            terminal=None,
        )
    finally:
        for server in ss.values():
            server.close()
    out["seconds"] = time.perf_counter() - start
    out["physical_nn_rows_including_setup"] = {k: s.rows for k, s in ss.items()}
    out["model_unchanged"] = sha(modelpath) == modelhash
    if not out["model_unchanged"]:
        raise RuntimeError("frozen model changed during benchmark")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--lane", choices=LANES)
    args = ap.parse_args()
    if args.plan:
        print(json.dumps(plan(), sort_keys=True))
        return
    if not args.run:
        ap.error("explicit --run required after parent freezes the manifest")
    verify_inputs()
    p = plan()
    OUT.mkdir(parents=True, exist_ok=True)
    planpath = OUT / "PLAN.json"
    if planpath.exists():
        if read(planpath) != p:
            raise RuntimeError("generic plan changed after first run")
    else:
        write(planpath, p)
    selected = [j for j in p["jobs"] if args.lane is None or j["lane"] == args.lane]
    summary = []
    for job in selected:
        path = OUT / (job["id"] + ".json")
        if path.exists():
            row = read(path)
            if row["job"] != job or row["source"] != BASE:
                raise RuntimeError("stale result identity")
        else:
            row = play(job)
            write(path, row)
        summary.append(
            dict(
                id=job["id"],
                lane=job["lane"],
                status=row["status"],
                candidate_wdl=row["candidate_wdl"],
                seconds=row["seconds"],
                sha=sha(path),
            )
        )
        print(
            "GENERIC",
            job["id"],
            row["status"],
            row["candidate_wdl"],
            round(row["seconds"], 3),
            flush=True,
        )
    write(
        OUT / ("SUMMARY_" + (args.lane or "all") + ".json"),
        dict(
            results=summary,
            counts=dict(Counter(r["status"] for r in summary)),
            limitations=LIMITATIONS,
            plan_sha=sha(planpath),
        ),
    )
    verify_inputs()


if __name__ == "__main__":
    main()
