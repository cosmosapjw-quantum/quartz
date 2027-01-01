#!/usr/bin/env python3
"""Origin151 native learner: B / corrected-label S5R / guarded LC151.

All three use matching initializations, historical group-disjoint root data,
fixed 48 updates and the same current pointwise CE+MSE implementation.
S5R and LC151 consume only the identical native-revalidated auxiliary subset.
No post-play or inner diagnostic chooses checkpoints or hyperparameters.
"""

from common151 import *
import argparse, concurrent.futures as cf, copy, random, time
from collections import Counter, defaultdict

os.environ.update(env())
sys.path.insert(0, str(ROOT / "scripts/p2"))
from learning151 import tensors_native, root_loss, lc_step, aggregate_native
from certify_aux151 import aux_key

OUT = RUN / "native"
BIN = RUN / "mcts_demo151"
OLD = ROOT.parent / "quartz_origin150_direct_decision_20261204"
OLD_DOC = OLD / "docs/research/quartz_origin150_direct_decision_20261204"
SEEDS = (1515101, 1515103)
ARENA_SEEDS = (1514101, 1514103)
ARMS = ("B", "S5R", "LC151")
CONTRASTS = (
    ("S5RvsB", "B", "S5R"),
    ("LC151vsB", "B", "LC151"),
    ("LC151vsS5R", "S5R", "LC151"),
)
PLAN = dict(
    schema="quartz_origin151_native_learning_v1",
    arms=ARMS,
    seeds=SEEDS,
    lanes=23,
    fits=138,
    steps=48,
    lr=0.08,
    aux_beta=0.5,
    kappa=1.0,
    guard_tolerance=1e-7,
    root_trial_grid=[1.0, 0.5, 0.25, 0.0],
    correction_trial_grid=[1.0, 0.5, 0.25, 0.0],
    same_initialization=True,
    selection="fixed final update; no outcome or validation model selection",
    auxiliary="same revalidated corrected subset in S5R and LC151; unknown excluded",
    baseline="shared pointwise weighted CE+MSE helper; algebraic legacy objective with combined float32 summation",
    S5R="legacy S5 policy half-mixture/value target recipe with repaired labels",
    LC151="same-state full policy/value signed contrast; old conflict projection, relative norm cap, finite current-theta root trials",
    empty_aux="all arms exact baseline SGD parameter semantics",
    arena_seeds=ARENA_SEEDS,
    contrasts=CONTRASTS,
    arena_invocations=138,
    games=552,
    arena_cli="hetero150",
    arena_cap=16,
    search_both_sides="B",
    workers_max=2,
    horizon_extra_plies=96,
    censored_is_draw=False,
    arena_timeout_seconds=180,
    independence="shared two opening families per lane; optimizer and color repeats are not independent roots",
)


def save(p, z):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".partial")
    tmp.write_text(json.dumps(z, sort_keys=True, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, p)


def same(p, z):
    z = json.loads(json.dumps(z))
    if Path(p).exists():
        assert read(p) == z, ("changed frozen identity", str(p))
    else:
        save(p, z)
    return z


def recipes():
    sys.path.insert(0, str(OLD_DOC))
    import train150 as t
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert t.P["epochs"] == 48 and t.P["lr"] == 0.08 and t.P["aux_beta"] == 0.5
    assert len(t.P["lanes"]) == 23
    return t, torch


def prepare():
    verify_static()
    OUT.mkdir(parents=True, exist_ok=True)
    return same(OUT / "PLAN151.json", PLAN)


def inputs(t):
    paths = {
        Path(__file__).resolve(),
        ROOT / "scripts/p2/learning151.py",
        OUT / "PLAN151.json",
        OUT / "CERTIFICATES.json",
        BIN,
        OLD_DOC / "PLAN150.json",
        OLD_DOC / "RUN_TRAIN150.json",
    }
    for module in list(sys.modules.values()):
        value = getattr(module, "__file__", None)
        if value:
            p = Path(value).resolve()
            if p.is_file() and OLD in p.parents and p.suffix == ".py":
                paths.add(p)
    for split in ("train", "calibration", "test"):
        for lane in t.P["lanes"]:
            p = ORUN / f"{split}_{lane}.jsonl"
            if p.exists():
                paths.add(p)
    return {str(p): sha(p) for p in sorted(paths)}


def corrected_aux(lane, aux, cert):
    retained = []
    counts = Counter()
    for root, pair in aux:
        key = aux_key(lane, root["family"], pair)
        row = cert["lookup"][key]
        counts[row["status"]] += 1
        if not row["usable"]:
            continue
        assert sha(row["receipt"]) == row["receipt_sha"]
        changed = copy.deepcopy(pair)
        z = changed["exact"]
        z["value_exact"] = row["corrected_value"]
        z["policy_exact"] = row["corrected_policy"]
        z["support"] = row["corrected_support"]
        retained.append((root, changed))
    families = Counter(r["family"] for r, pair in retained)
    return retained, families, dict(counts)


def auxiliary_tensors(aux, families, n):
    if not aux:
        return None, 0.0, {}
    empirical = []
    exact = []
    for root, pair in aux:
        z = pair["exact"]
        w = 0.5 / families[root["family"]]
        empirical.append((z["x"], z["legal"], z["empirical"], z["value_empirical"], w))
        exact.append((z["x"], z["legal"], z["policy_exact"], z["value_exact"], w))
    b = tensors_native(empirical, n)
    e = tensors_native(exact, n)
    import torch

    assert (
        torch.equal(b[0], e[0]) and torch.equal(b[1], e[1]) and torch.equal(b[4], e[4])
    )
    out = dict(
        x=b[0],
        mask=b[1],
        empirical_policy=b[2],
        exact_policy=e[2],
        empirical_value=b[3],
        exact_value=e[3],
        weights=b[4],
    )
    stats = dict(
        rows=len(aux),
        total_weight=sum(r[-1] for r in empirical),
        empirical_sha=hashlib.sha256(
            json.dumps(empirical, separators=(",", ":")).encode()
        ).hexdigest(),
        exact_sha=hashlib.sha256(
            json.dumps(exact, separators=(",", ":")).encode()
        ).hexdigest(),
        policy_changed_rows=sum(
            max(
                abs(a - b)
                for a, b in zip(p["exact"]["empirical"], p["exact"]["policy_exact"])
            )
            > 1e-6
            for r, p in aux
        ),
        value_changed_rows=sum(
            abs(p["exact"]["value_empirical"] - p["exact"]["value_exact"]) > 1e-6
            for r, p in aux
        ),
        exact_value_histogram=dict(
            Counter(str(p["exact"]["value_exact"]) for r, p in aux)
        ),
        scope="same exact-selected auxiliary state; no literal relabel of a distinct root row",
    )
    return out, stats["total_weight"], stats


def train(t, torch, identity):
    dest = OUT / "TRAIN151.json"
    if dest.exists():
        z = read(dest)
        assert z["identity"] == identity
        for p, h in z["model_hashes"].items():
            assert sha(OUT / p) == h
        return z
    rows = t.getrows("train")
    cert = read(OUT / "CERTIFICATES.json")
    assert cert["identity"]["binary_sha"] == sha(BIN)
    lanes = {}
    models = {}
    for lane in sorted(rows):
        fit, inner, oldaux, oldstats, oldfamilies = t.partition(rows[lane])
        aux, families, cstatus = corrected_aux(lane, oldaux, cert)
        n = fit[0]["n_actions"]
        root_records = t.records(fit, "B")
        s5 = t.records(fit, "S5", aux, families)
        rt = tensors_native(root_records, n)
        it = tensors_native(t.records(inner, "B"), n)
        st = tensors_native(s5, n)
        at, aux_weight, astats = auxiliary_tensors(aux, families, n)
        lam = aux_weight / len(fit)
        assert 0 <= lam <= 0.5
        _, rb = aggregate_native(root_records)
        _, rb_s5 = aggregate_native(s5)
        stat = dict(
            raw_roots=len(rows[lane]),
            fit_roots=len(fit),
            inner_roots=len(inner),
            excluded_roots=len(rows[lane]) - len(fit) - len(inner),
            n_actions=n,
            fit_families=[r["family"] for r in fit],
            inner_families=[r["family"] for r in inner],
            historical_aux=oldstats,
            certification_status=cstatus,
            usable_aux=len(aux),
            auxiliary=astats,
            lambda_aux=lam,
            rb_root=rb,
            rb_s5=rb_s5,
            rb_use="objective/forward support diagnostic; unchanged row computation in primary fits",
            targets=dict(root_sha=t.recsha(root_records), S5R_sha=t.recsha(s5)),
            seeds={},
        )
        for seed in SEEDS:
            torch.manual_seed(seed)
            init = t.Net(n)
            init_sha = hashlib.sha256(t.bytes_net(init, n)).hexdigest()
            folder = OUT / "models" / lane / str(seed)
            folder.mkdir(parents=True, exist_ok=True)
            fitrecs = {}
            for arm in ARMS:
                p = folder / (arm + ".bin")
                rp = folder / (arm + ".fit.json")
                ident = dict(
                    identity=identity,
                    lane=lane,
                    seed=seed,
                    arm=arm,
                    init_sha=init_sha,
                    root_sha=stat["targets"]["root_sha"],
                    S5R_sha=stat["targets"]["S5R_sha"],
                    aux_sha=astats,
                    lambda_aux=lam,
                )
                if rp.exists():
                    rec = read(rp)
                    assert rec["fit_identity"] == ident and sha(p) == rec["model_sha"]
                    fitrecs[arm] = rec
                    models[str(p.relative_to(OUT))] = rec["model_sha"]
                    continue
                assert not p.exists(), ("model without completed receipt", str(p))
                net = copy.deepcopy(init)
                assert hashlib.sha256(t.bytes_net(net, n)).hexdigest() == init_sha
                main = st if arm == "S5R" else rt
                multiplier = float(main[-1].sum()) / len(fit)
                curve = []
                steps = []
                physical_rows = 0
                diagnostic_rows = 0
                w0 = time.perf_counter_ns()
                c0 = time.process_time_ns()

                def measure(epoch):
                    nonlocal diagnostic_rows
                    root = t.measure(net, rt)
                    weighted = t.measure(net, st)
                    diagnostic_rows += len(fit) + len(s5)
                    return dict(epoch=epoch, fit_root=root, S5R_objective=weighted)

                curve.append(measure(0))
                for epoch in range(48):
                    if arm == "LC151":
                        log = lc_step(
                            net, rt, at, lr=0.08, lam=lam, kappa=1.0, tolerance=1e-7
                        )
                        ar = 1 if at is not None else 0
                        log["physical_forward_rows"] = (
                            log["forward_passes"] - ar
                        ) * len(fit) + ar * len(aux)
                        physical_rows += log["physical_forward_rows"]
                        steps.append(log)
                    else:
                        net.zero_grad(set_to_none=True)
                        clock = time.process_time_ns()
                        wall = time.perf_counter_ns()
                        objective = root_loss(net, main) * multiplier
                        assert torch.isfinite(objective)
                        objective.backward()
                        with torch.no_grad():
                            for parameter in net.parameters():
                                parameter.add_(parameter.grad, alpha=-0.08)
                        steps.append(
                            dict(
                                cpu_ns=time.process_time_ns() - clock,
                                wall_ns=time.perf_counter_ns() - wall,
                                forward_passes=1,
                                backward_passes=1,
                                physical_forward_rows=len(main[0]),
                                objective=float(objective.detach()),
                            )
                        )
                        physical_rows += len(main[0])
                    if (epoch + 1) % 8 == 0:
                        curve.append(measure(epoch + 1))
                inner_result = t.measure(net, it)
                diagnostic_rows += len(inner)
                cpu = time.process_time_ns() - c0
                wall = time.perf_counter_ns() - w0
                payload = t.bytes_net(net, n)
                tmp = p.with_name(p.name + ".partial")
                tmp.write_bytes(payload)
                assert t.bytes_net(t.load_net(tmp, n), n) == payload
                os.replace(tmp, p)
                rec = dict(
                    fit_identity=ident,
                    model_sha=sha(p),
                    init_sha=init_sha,
                    steps=48,
                    optimizer="SGD / empirical finite guard"
                    if arm == "LC151"
                    else "SGD",
                    lr=0.08,
                    params=sum(q.numel() for q in net.parameters()),
                    curve=curve,
                    inner_fixed_diagnostic=inner_result,
                    step_receipts=steps,
                    training_update_forward_rows=physical_rows,
                    diagnostic_forward_rows=diagnostic_rows,
                    total_physical_forward_rows=physical_rows + diagnostic_rows,
                    train_wall_ns=wall,
                    train_cpu_ns=cpu,
                    byte_alias_init=sha(p) == init_sha,
                    selection="none",
                    cost_semantics="train_cpu_ns total; trial_cpu_ns is subset of root forward; never add subtotal twice",
                )
                save(rp, rec)
                fitrecs[arm] = rec
                models[str(p.relative_to(OUT))] = rec["model_sha"]
            hashes = {a: fitrecs[a]["model_sha"] for a in ARMS}
            if at is None:
                assert len(set(hashes.values())) == 1, (
                    "empty aux baseline identity",
                    lane,
                    seed,
                )
            stat["seeds"][str(seed)] = dict(
                fits=fitrecs,
                model_hashes=hashes,
                aliases=[
                    [a, b]
                    for i, a in enumerate(ARMS)
                    for b in ARMS[i + 1 :]
                    if hashes[a] == hashes[b]
                ],
            )
        same(OUT / "models" / lane / "LANE151.json", stat)
        lanes[lane] = stat
        print("NATIVE151_FIT", lane, "6", len(fit), len(aux), flush=True)
    assert len(models) == 138
    result = dict(
        identity=identity,
        plan=PLAN,
        lanes=lanes,
        model_hashes=models,
        actual_fits=len(models),
        torch=torch.__version__,
        device="cpu",
        label_provenance=str(OUT / "CERTIFICATES.json"),
        root_data="unchanged historical empirical root targets, common to all arms",
        baseline_numerics="current root_loss combines CE/MSE before row sum; algebraically legacy objective, no historical byte-identity assertion",
        inference="finite pilot; repeated roots/seeds and hash aliases are not independent strength evidence",
    )
    save(dest, result)
    return result


def history_inventory(lane):
    histories = set()
    features = set()
    counts = {}
    for split in ("train", "calibration", "test"):
        p = ORUN / f"{split}_{lane}.jsonl"
        if not p.exists():
            continue
        k = 0
        for line in p.open():
            if not line.strip():
                continue
            r = json.loads(line)
            histories.add(tuple(r["history"]))
            features.add(tuple(r["x"]))
            k += 1
        counts[split] = k
    return histories, features, counts


def inspect_games(path, lane):
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    assert len(rows) == 4
    assert {(g["family"], g["swap"]) for g in rows} == {
        (s, c) for s in ARENA_SEEDS for c in (False, True)
    }
    historical, features, counts = history_inventory(lane)
    outcomes = Counter(win=0, draw=0, loss=0, censored=0)
    costs = {"B": Counter(), "Q": Counter()}
    games = []
    for g in rows:
        assert g["lane"] == lane and g["type"] == "game" and g["split"] == "arena"
        assert len(g["history"]) == g["initial_plies"] + len(g["moves"])
        if g["terminal"]:
            assert g["candidate_wdl"] in (-1, 0, 1)
            outcomes[{-1: "loss", 0: "draw", 1: "win"}[g["candidate_wdl"]]] += 1
        else:
            assert g["candidate_wdl"] is None
            outcomes["censored"] += 1
        for j, m in enumerate(g["moves"]):
            q = m["receipt"]
            net = m["network"]
            assert net in costs and (net == "Q") == (
                m["player"] == g["candidate_player"]
            )
            assert q["arm"] == "B" and q["cap"] == 16
            assert q["best"] in q["legal"] and q["best_debug"] in q["legal_debug"]
            assert q["best"] == g["history"][g["initial_plies"] + j]
            assert 0 <= q["evals"] <= q["visits"] + 1 and 0 <= q["visits"] <= 16
            costs[net]["moves"] += 1
            for key in (
                "evals",
                "visits",
                "wall_ns",
                "thread_cpu_ns",
                "child_cpu_ns",
                "audit_cpu_ns",
                "audit_wall_ns",
                "export_cpu_ns",
                "export_wall_ns",
            ):
                costs[net][key] += q[key]
            costs[net]["proof_nodes"] += sum(
                q[k]["nodes"] for k in ("guard", "observed", "paid")
            )
        initial = g["history"][: g["initial_plies"]]
        info = {
            k: g[k]
            for k in (
                "family",
                "swap",
                "initial_plies",
                "candidate_player",
                "terminal",
                "candidate_wdl",
            )
        }
        info.update(
            initial_history=initial,
            initial_history_sha=hashlib.sha256(
                json.dumps(initial, separators=(",", ":")).encode()
            ).hexdigest(),
            historical_action_sequence_overlap=tuple(initial) in historical,
            identity_scope="action sequence only; possible Chess policy aliases, no full-state non-overlap proof",
        )
        games.append(info)
    return dict(
        outcomes=dict(outcomes),
        costs={k: dict(v) for k, v in costs.items()},
        games=games,
        historical_panel_sizes=counts,
        receipt_validation="native legality/history/accounting; native authoritative game outcome; no independent referee claim",
        evaluator_count_semantics="native physical SmallNet calls, including root calls",
        source_novelty="fresh declared seeds and initial action sequences checked; transposed-state uniqueness not asserted",
    )


def arena_job(job, identity, training):
    lane, seed, contrast, base, candidate = job
    folder = OUT / "arenas" / lane / str(seed) / contrast
    folder.mkdir(parents=True, exist_ok=True)
    rp = folder / "RUN.json"
    if rp.exists():
        z = read(rp)
        assert z["identity"] == identity
        assert (
            sha(OUT / z["stdout"]) == z["stdout_sha"]
            and sha(OUT / z["stderr"]) == z["stderr_sha"]
        )
        return z
    inp = folder / "inputs"
    inp.mkdir(exist_ok=True)
    hashes = {}
    for side, arm in (("B", base), ("Q", candidate)):
        source = OUT / "models" / lane / str(seed) / (arm + ".bin")
        h = training["model_hashes"][str(source.relative_to(OUT))]
        assert sha(source) == h
        dest = inp / (side + ".bin")
        if dest.exists():
            assert sha(dest) == h
        else:
            tmp = dest.with_name(dest.name + ".partial")
            tmp.write_bytes(source.read_bytes())
            os.replace(tmp, dest)
        hashes[side] = h
    argv = [str(BIN), "--hetero150", lane, "arena", str(inp)]
    e = env()
    e["QUARTZ151_ARENA_SEEDS"] = "1514101,1514103"
    raw = folder / "stdout.jsonl"
    err = folder / "stderr.log"
    assert not raw.exists() and not err.exists(), (
        "unfinished arena retained",
        str(folder),
    )
    start = time.perf_counter()
    status = "completed"
    rc = None
    error = None
    with raw.open("x") as f, err.open("x") as g:
        try:
            result = subprocess.run(
                argv, cwd=ROOT, env=e, stdout=f, stderr=g, timeout=180
            )
            rc = result.returncode
            if rc != 0:
                status = "failed"
        except subprocess.TimeoutExpired:
            status = "timeout"
        except OSError as exc:
            status = "launch_failed"
            error = repr(exc)
    result = dict(
        identity=identity,
        lane=lane,
        seed=seed,
        contrast=contrast,
        base_arm=base,
        candidate_arm=candidate,
        argv=argv,
        arena_seeds=list(ARENA_SEEDS),
        status=status,
        returncode=rc,
        error=error,
        elapsed_seconds=time.perf_counter() - start,
        binary_sha=sha(BIN),
        model_hashes=hashes,
        byte_alias=hashes["B"] == hashes["Q"],
        stdout=str(raw.relative_to(OUT)),
        stdout_sha=sha(raw),
        stderr=str(err.relative_to(OUT)),
        stderr_sha=sha(err),
    )
    if status == "completed":
        try:
            result.update(inspect_games(raw, lane))
        except Exception as exc:
            result.update(status="invalid_output", error=repr(exc))
    save(rp, result)
    print(
        "NATIVE151_GAME",
        lane,
        seed,
        contrast,
        result["status"],
        result.get("outcomes"),
        flush=True,
    )
    return result


def arenas(training, identity, workers):
    path = OUT / "ARENA151.json"
    if path.exists():
        z = read(path)
        assert z["identity"] == identity
        for r in z["results"]:
            assert sha(OUT / r["stdout"]) == r["stdout_sha"]
        return z
    jobs = [
        (lane, seed, *c)
        for lane in sorted(training["lanes"])
        for seed in SEEDS
        for c in CONTRASTS
    ]
    random.Random(151_20261204).shuffle(jobs)
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        result = list(pool.map(lambda j: arena_job(j, identity, training), jobs))
    result.sort(key=lambda r: (r["lane"], r["seed"], r["contrast"]))
    totals = defaultdict(Counter)
    aliases = defaultdict(Counter)
    for r in result:
        if r["status"] == "completed":
            (aliases if r["byte_alias"] else totals)[r["contrast"]].update(
                r["outcomes"]
            )
    output = dict(
        identity=identity,
        results=result,
        planned_games=552,
        completed_games=sum(len(r.get("games", [])) for r in result),
        invocations=len(result),
        statuses=dict(Counter(r["status"] for r in result)),
        nonalias_outcomes={k: dict(v) for k, v in totals.items()},
        alias_outcomes={k: dict(v) for k, v in aliases.items()},
        inference="descriptive lane/opening clusters shared across seeds, colors and contrasts; no iid552-game inference",
    )
    save(path, output)
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("prepare", "train", "arena", "all"))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    assert 1 <= args.workers <= 2
    prepare()
    if args.phase == "prepare":
        print(json.dumps(PLAN, indent=2))
        return
    t, torch = recipes()
    hashes = inputs(t)
    identity = dict(
        base=BASE,
        input_hashes=hashes,
        plan_sha=sha(OUT / "PLAN151.json"),
        certificate_sha=sha(OUT / "CERTIFICATES.json"),
        binary_sha=sha(BIN),
    )
    same(OUT / "INPUTS151.json", identity)
    training = (
        train(t, torch, identity)
        if args.phase in ("train", "all")
        else read(OUT / "TRAIN151.json")
    )
    assert training["identity"] == identity
    if args.phase in ("arena", "all"):
        result = arenas(training, identity, args.workers)
        assert result["statuses"] == {"completed": 138}, result["statuses"]
        assert result["completed_games"] == 552
    for p, h in hashes.items():
        assert sha(p) == h, ("input changed", p)
    verify_static()
    print("NATIVE151_COMPLETE", args.phase, flush=True)


if __name__ == "__main__":
    main()
