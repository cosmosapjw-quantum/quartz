"""Origin102 first-return calibration and a one-pair, proof-safe controller."""
import argparse
import itertools
import math
import platform
import sys
from collections import Counter
from pathlib import Path

from paths102 import D, RUN, read, sha, write
import neural100
import numpy as np


PAIR_ARMS = ("CAL_PRIOR", "FIXED_ADD", "FIXED_FULL", "KG_ADD", "KG_FULL")
PRICE = 0.02
ALPHA = 2.0
RTOL, ATOL = 5e-12, 5e-13
ELL = np.array([0., -1., 0., 1.])
OBS = [0, 2]
J = np.r_[24:48, 0:24]
T = [2, 3, 0, 1]
DATA = RUN / "theory/PAIRED_HISTORICAL_ROOTS102.jsonl"
DATA_HASH = "6a709e3d19a4e45d47712e39d9f50aa3215380197778fa60610ca1e73ea8949a"
FEATURE_HASH = "2fddaec3786caf86169387c899bd0ed0c1b1381864dc2010887d36e480ee3d22"
CAL = RUN / "calibration"
MOD = D / "PAIR_MODEL102.json"


def gain(m, s):
    """One-pair Gaussian gain. erfc gives the lower tail without subtracting from 1."""
    if not math.isfinite(m) or not math.isfinite(s) or s < 0:
        raise ValueError("invalid KG inputs")
    if s == 0:
        return 0.
    d = abs(m)
    z = d / s
    pdf = math.exp(-0.5 * z * z) / math.sqrt(2. * math.pi)
    if pdf == 0.:
        # This branch is only used for bounded game utilities/scales.
        return 0.
    return max(0., s * pdf - 0.5 * d * math.erfc(z / math.sqrt(2.)))


def choose_pair(s):
    safe = set(s["safe"])
    eligible = {a for a, l, u in s["bounds"] if a in safe and l < u}
    ranked = sorted(((-p, a) for a, n, w, p in s["edges"] if a in eligible))
    return tuple(a for _, a in ranked[:2])


def pair_features(s, seed, pair):
    if s["k"] != 0 or len(pair) != 2 or pair[0] == pair[1]:
        raise ValueError("raw features require an initial snapshot and a distinct pair")
    return neural100.aux_features(s, seed, pair).reshape(48)


def spd(a, shape, name):
    if a.shape != shape or not np.isfinite(a).all() or not np.array_equal(a, a.T):
        raise ValueError(f"{name} must be a finite symmetric {shape} matrix")
    np.linalg.cholesky(a)


class Model:
    """Compile one fitted artifact. Inputs are ordered 48-vector and root-backed returns."""
    def __init__(self, artifact):
        self.M, self.P, self.S = (np.asarray(artifact[k], dtype=float) for k in ("M", "P", "S"))
        spd(self.P, (48, 48), "P")
        spd(self.S, (4, 4), "S")
        if self.M.shape != (48, 4) or not np.isfinite(self.M).all():
            raise ValueError("invalid M")
        if not np.array_equal(self.M[J][:, T], self.M) or not np.array_equal(self.S[T][:, T], self.S):
            raise ValueError("expected the fitted, swap-equivariant model")
        self.beta = self.M @ ELL
        self.B = self.M[:, OBS]
        self.modes = {}
        for mode in ("FULL", "ADD"):
            cov = self.S.copy()
            if mode == "ADD":
                cov[:2, 2:] = cov[2:, :2] = 0.
            V = cov[np.ix_(OBS, OBS)]
            c = (cov @ ELL)[OBS]
            a = np.linalg.solve(V, c)
            # Exact arm-swap makes the two slopes opposite. Remove solve roundoff.
            a = (a - a[::-1]) * .5
            post = self.beta - self.B @ a
            s2, v = float(c @ a), float(ELL @ cov @ ELL)
            if not 0. <= s2 <= v or not np.isfinite([s2, v]).all():
                raise ValueError("invalid Schur projection")
            self.modes[mode] = dict(cov=cov, a=a, post=post, s2=s2, v=v)

    def predict(self, x, mode="FULL"):
        x = np.asarray(x, dtype=float)
        kernel = self.modes[mode]
        # The two halves of each gap coefficient are negatives. Project the
        # feature difference first so identical arms yield an exact zero.
        m = float((x[:24] - x[24:]) @ self.beta[:24])
        t = float(1. + x @ self.P @ x)
        if not t >= 1. or not math.isfinite(t):
            raise ValueError("invalid predictive leverage")
        s2 = t * kernel["s2"]
        return dict(m=m, mO=(x @ self.B).tolist(), t=t, s2=s2, v=t*kernel["v"],
                    post_variance=t*(kernel["v"]-kernel["s2"]), gain=gain(m, math.sqrt(s2)))

    def condition(self, x, observation, mode="FULL"):
        x, o = np.asarray(x, dtype=float), np.asarray(observation, dtype=float)
        if o.shape != (2,) or not np.isfinite(o).all():
            raise ValueError("expected two finite root-backed returns")
        kernel = self.modes[mode]
        return float((x[:24] - x[24:]) @ kernel["post"][:24] + kernel["a"][0] * (o[0]-o[1]))


class Controller:
    def __init__(self, model, seed, arm):
        if arm not in PAIR_ARMS or seed not in (41, 101, 211):
            raise ValueError("unknown Origin102 arm or checkpoint")
        self.model, self.seed, self.arm = model, seed, arm
        self.mode = "ADD" if arm.endswith("ADD") else "FULL"
        self.events = []
        self.pending = None

    def __call__(self, s):
        if not self.events and s["k"] == 0:
            pair = choose_pair(s)
            if any(e[1] != 0 for e in s["edges"]):
                raise ValueError("expected initial zero-visit edges")
            if len(pair) < 2:
                inc = s["incumbent"]
                if inc not in s["safe"]:
                    inc = min((-p, a) for a, n, w, p in s["edges"] if a in s["safe"])[1]
                self.events.append(dict(k=0, arm=self.arm, pair=list(pair), bought=False, move=inc,
                                        bypass_reason="fewer_than_two_safe_unresolved"))
                return {"move": inc}
            x = pair_features(s, self.seed, pair)
            p = self.model.predict(x, self.mode)
            prior = pair[int(p["m"] > 0.)]
            buy = self.arm.startswith("FIXED") or (self.arm.startswith("KG") and p["gain"] > PRICE)
            event = dict(k=0, arm=self.arm, pair=list(pair), prior=prior, bought=buy, **p)
            self.events.append(event)
            if buy:
                self.pending = (pair, x, tuple(s["history"]))
                return {"actions": list(pair)}
            event["move"] = prior
            return {"move": prior}
        if s["k"] != 2 or self.pending is None:
            raise ValueError("controller accepts one initial view and one requested pair receipt")
        pair, x, history = self.pending
        batch = s["last_batch"]
        if list(pair) != batch["actions"] or tuple(s["history"]) != history or len(batch["visits"]) != 2:
            raise ValueError("receipt does not match requested pair and root")
        edges = {a: (n, w) for a, n, w, p in s["edges"]}
        observed = []
        for a, visit in zip(pair, batch["visits"]):
            o = visit["root_return"]
            if (visit["action"] != a or a not in s["safe"] or not -1. <= o <= 1.
                    or edges[a] != (1, o) or visit["before"] != [0, 0.] or visit["after"] != [1, o]):
                raise ValueError("invalid first-return receipt")
            observed.append(o)
        posterior = self.model.condition(x, observed, self.mode)
        move = pair[int(posterior > 0.)]
        self.events.append(dict(k=2, arm=self.arm, pair=list(pair), observation=observed, posterior=posterior, move=move))
        self.pending = None
        return {"move": move}


def source_ids():
    if sha(DATA) != DATA_HASH or sha(neural100.__file__) != FEATURE_HASH:
        raise ValueError("unexpected historical data or raw feature map")
    return {Path(p).name:sha(p) for p in [__file__, neural100.__file__, DATA,
            D/"paths102.py", D/"COMPUTATIONAL_CONTRACT102.md", D/"NUMERICAL102.md",
            D/"THEORY102.md", D/"DATA_AVAILABILITY102.json", D/"LABEL_CONTRACT102.json"]}


def dataset():
    import json
    roots = [json.loads(line) for line in DATA.read_text().splitlines()]
    rows = []
    for q in roots:
        for b, r in itertools.combinations(q["actions"], 2):
            # Designate the higher-prior arm as b for label diagnostics. Both
            # orientations receive equal fitting mass irrespective of ranking.
            priors = {a:p for a, n, w, p in q["initial"]["edges"]}
            pair = sorted((b, r), key=lambda a: (-priors[a], a))
            x = pair_features(q["initial"], q["seed"], pair)
            z = []
            for a in pair:
                y, cost = q["labels"][str(a)]
                ret = q["returns"][str(a)]
                if y not in (-1, 0, 1) or cost < 0 or not -1. <= ret <= 1.:
                    raise ValueError("invalid historical target")
                z.extend([ret, y - .01 * cost])
            rows.append((q["family"], x, np.array(z)))
    fam = np.array([r[0] for r in rows])
    counts = Counter(fam)
    if (len(roots), len(rows), len(counts)) != (192, 238, 115):
        raise ValueError("historical manifest count mismatch")
    return roots, fam, np.stack([r[1] for r in rows]), np.stack([r[2] for r in rows]), np.array([1/counts[f] for f in fam])


def fit_arrays(X, Z, w):
    X = np.vstack((X, X[:, J]))
    Z = np.vstack((Z, Z[:, T]))
    w = np.tile(w/2, 2)
    A = ALPHA*np.eye(48) + X.T @ (w[:, None]*X)
    A = (A + A.T)/2
    B = X.T @ (w[:, None]*Z)
    P = np.linalg.solve(A, np.eye(48))
    M = np.linalg.solve(A, B)
    P = (P + P.T)/2
    raw_P, raw_M = P.copy(), M.copy()
    P = (P + P[J][:, J])/2
    M = (M + M[J][:, T])/2
    E = Z - X @ M
    S = (np.eye(4) + E.T @ (w[:, None]*E) + ALPHA*M.T @ M)/(2 + w.sum())
    raw_S = S.copy()
    S = (S + S.T)/2
    S = (S + S[T][:, T])/2
    artifact = {k:a.tolist() for k, a in (("P", P), ("M", M), ("S", S))}
    adjustments = [float(np.max(np.abs(a-b))) for a,b in ((P,raw_P),(M,raw_M),(S,raw_S))]
    for a,b in ((P,raw_P),(M,raw_M),(S,raw_S)):
        np.testing.assert_allclose(a,b,rtol=RTOL,atol=ATOL)
    diag = dict(sum_weight=float(w.sum()), n_oriented=len(w), condition_A=float(np.linalg.cond(A)),
                min_eigen_P=float(np.linalg.eigvalsh(P)[0]), min_eigen_S=float(np.linalg.eigvalsh(S)[0]),
                condition_S=float(np.linalg.cond(S)), normal_equation_max_abs=float(abs(A @ M - B).max()),
                inverse_residual_max_abs=float(abs(A @ P - np.eye(48)).max()),
                symmetry_adjustment_max_abs=dict(zip(("P","M","S"), adjustments)))
    return artifact, diag

def scalar_scores(error, variance, prefix):
    z = error / math.sqrt(variance)
    return {prefix+"_mse": error**2, prefix+"_mae": abs(error), prefix+"_bias_actual_minus_pred": error,
            prefix+"_coverage95": float(abs(z)<=1.959963984540054),
            prefix+"_nll": .5*(math.log(2*math.pi*variance)+z*z)}


def score_rows(model, X, Z, weights, families):
    scores = []
    for x, z, w, family in zip(X,Z,weights,families):
        row = {"family":str(family), "weight":float(w)}
        o = z[OBS]
        actual = float(z @ ELL)
        for mode in ("FULL","ADD"):
            p = model.predict(x, mode)
            cov = model.modes[mode]["cov"] * p["t"]
            V = cov[np.ix_(OBS, OBS)]
            err = o - p["mO"]
            row[mode+"_obs_joint_nll"] = float(.5*(2*math.log(2*math.pi)+np.linalg.slogdet(V)[1]+err@np.linalg.solve(V,err)))
            obs_scores = [scalar_scores(err[j],V[j,j],"obs") for j in (0,1)]
            row.update({mode+"_"+k:(obs_scores[0][k]+obs_scores[1][k])/2 for k in obs_scores[0]})
            post = model.condition(x,o,mode)
            for mean, variance, key in ((p["m"],p["v"],"prior_gap"),(post,p["post_variance"],"post_gap")):
                row.update({mode+"_"+k:v for k,v in scalar_scores(actual-mean,variance,key).items()})
            prior_u = z[3] if p["m"]>0 else z[1]
            post_u = z[3] if post>0 else z[1]
            buy = p["gain"]>PRICE
            row[mode+"_kg_purchase"] = float(buy)
            row[mode+"_model_gain"] = p["gain"]
            row[mode+"_label_fixed_minus_cal_prior_gross"] = float(post_u-prior_u)
            row[mode+"_label_kg_minus_cal_prior_price_charged"] = float(buy*(post_u-prior_u-PRICE))
        scores.append(row)
    return scores


def summarize(rows):
    mass = math.fsum(r["weight"] for r in rows)
    scores = {k:math.fsum(r["weight"]*r[k] for r in rows)/mass for k in rows[0] if k not in ("family","weight")}
    for k in list(scores):
        if k.endswith("_mse"):
            scores[k[:-3]+"rmse"] = math.sqrt(scores.pop(k))
    return dict(families=len({r["family"] for r in rows}), unordered_pairs=len(rows), sum_weight=mass, metrics=scores)


def fit():
    sources = source_ids()
    _, family, X, Z, w = dataset()
    families = sorted(set(family))
    folds, oof = [], []
    for i in range(3):
        hold = families[i::3]
        valid = np.isin(family, hold)
        train = ~valid
        art, info = fit_arrays(X[train],Z[train],w[train])
        scored = score_rows(Model(art),X[valid],Z[valid],w[valid],family[valid])
        oof.extend(scored)
        folds.append(dict(fold=i, heldout_families=hold, training=info, heldout=summarize(scored)))
    art, info = fit_arrays(X,Z,w)
    art.update(schema="origin102-joint-pair-v1", target=["O_b","Y_b-.01*Cfuture_b","O_r","Y_r-.01*Cfuture_r"],
               alpha=ALPHA, price=PRICE, source_sha256=sources)
    write(MOD,art)
    report = dict(schema="origin102-calibration-fit-v1", python=sys.version, numpy=np.__version__,
                  model_sha256=sha(MOD), source_sha256=sources, folds=folds, production_fit=info,
                  oof=summarize(oof), family_weight_rule="one per family; equal pair mass; half per orientation",
                  metrics="95% marginal central predictive coverage; natural-log Gaussian density; equal-arm observation averages and 2D joint observation NLL",
                  sample="Historical GEOM continuation versus B32; observed older-allocation pairs oriented higher prior first; production top-two eligibility is not required for a historical training pair.",
                  retrospective="Label utility differences and KG rates on held-out historical pairs only; a purchased pair is charged .02. No prospective utility or fresh mass credit.",
                  evaluator_calls=0)
    write(D/"PAIR_FIT102.json",report)
    write(CAL/"FAMILY_OOF102.json",dict(source_sha256=sources, model_sha256=sha(MOD),
          families={f:summarize([r for r in oof if r["family"]==f]) for f in families}))
    print("fit",sha(MOD),summarize(oof)["families"],"families",len(oof),"OOF unordered pairs")


def verify():
    import copy
    import json
    import mpmath as mp
    mp.mp.dps = 50
    sources = source_ids()
    artifact = read(MOD)
    if sources != artifact["source_sha256"]:
        raise ValueError("model source mismatch; rerun fit on current source")
    model = Model(artifact)
    roots, family, X, Z, w = dataset()
    maxerr = Counter()
    def check(name, actual, expected):
        np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL, err_msg=name)
        maxerr[name] = max(maxerr[name], float(np.max(np.abs(np.asarray(actual)-np.asarray(expected)))))
    def check_gain(m,s):
        d, sigma = mp.mpf(abs(m)), mp.mpf(s)
        ref = 0 if s == 0 else sigma*mp.exp(-((d/sigma)**2)/2)/mp.sqrt(2*mp.pi) - d*mp.erfc(d/sigma/mp.sqrt(2))/2
        estimate = gain(m,s)
        check("mp_gain", estimate, float(ref))
        # Compare against the same float64 price constant used in production.
        if (estimate > PRICE) != (ref > mp.mpf(PRICE)):
            raise AssertionError(("KG gate", m,s,estimate,str(ref)))
    for x,z in zip(X,Z):
        for mode in ("FULL","ADD"):
            p = model.predict(x,mode)
            mu = x @ model.M
            shared = model.S
            if mode == "ADD":
                shared = np.block([[shared[:2,:2],np.zeros((2,2))],[np.zeros((2,2)),shared[2:,2:]]])
            sigma = (1. + x @ model.P @ x)*shared
            H = np.eye(4)[OBS]
            V, c = H @ sigma @ H.T, H @ sigma @ ELL
            direct = np.linalg.solve(V,c)
            s2 = float(c @ direct)
            post = float(mu @ ELL + (z[OBS] - H @ mu) @ direct)
            check("m",p["m"],mu @ ELL)
            check("mO",p["mO"],H @ mu)
            check("s2",p["s2"],s2)
            check("post_variance",p["post_variance"],ELL @ sigma @ ELL-s2)
            check("condition",model.condition(x,z[OBS],mode),post)
            ps = model.predict(x[J],mode)
            check("swap_m",ps["m"],-p["m"])
            check("swap_observation",ps["mO"][::-1],p["mO"])
            check("swap_s2",ps["s2"],p["s2"])
            check("swap_gain",ps["gain"],p["gain"])
            check("swap_condition",model.condition(x[J],z[OBS][::-1],mode),-post)
            check_gain(p["m"],math.sqrt(p["s2"]))
    fixture = read(D/"THEORY_CHECKS102.json")
    f = fixture["full_vs_partition_example"]
    # x=e_0, P=I => leverage factor 2; encode the example mean and
    # covariance directly, with swap-equivariant coefficients at row 24.
    M = np.zeros((48,4))
    M[0] = f["mu"]
    M[24] = M[0,T]
    example = Model(dict(M=M,P=np.eye(48),S=np.array(f["Sigma"])/2))
    x = np.eye(48)[0]
    for mode,key in (("FULL","full"),("ADD","partition")):
        pr, truth = example.predict(x,mode), f[key]
        for k,l in (("m","delta"),("v","variance"),("gain","kg"),("s2","mean_shift_variance"),("post_variance","posterior_variance")):
            check("fixed_example_"+k,pr[k],truth[l])
        check("fixed_example_condition",example.condition(x,f["observation"],mode),truth["posterior_mean"])
        assert (pr["gain"]>PRICE) == (mode == "ADD")
    zero = Model(dict(M=M,P=np.eye(48),S=np.eye(4)))
    assert zero.predict(x)["s2"] == zero.predict(x)["gain"] == 0
    for e in fixture["Gaussian_reference_examples"]:
        check("theory_gain_examples", gain(e["delta"],e["s"]),e["kg"])
    tie_x = np.tile(x[:24],2)
    assert model.predict(tie_x)["m"] == model.condition(tie_x,[.3,.3]) == 0.
    for zeta in (0.,.5,1.,3.,8.,20.,38.,50.):
        check_gain(zeta*.2,.2)
        check_gain(-zeta*.2,.2)
    check_gain(.1,0.)
    near = []
    for factor in (1.-1e-12,1.+1e-12):
        s = PRICE*math.sqrt(2*math.pi)*factor
        check_gain(0.,s)
        near.append(dict(m=0.,s=s,gain=gain(0.,s),buy=gain(0.,s)>PRICE))
    # Replay the production callback shape on an actual logged initial state,
    # selecting a root with both historical returns available for its top pair.
    q = next(q for q in roots if len(choose_pair(q["initial"]))==2 and
             all(str(a) in q["returns"] for a in choose_pair(q["initial"])))
    initial = q["initial"]
    pair = choose_pair(initial)
    after = copy.deepcopy(initial)
    after["k"] = 2
    after["last_batch"] = {"actions":list(pair),"visits":[]}
    for a in pair:
        o = q["returns"][str(a)]
        edge = next(e for e in after["edges"] if e[0] == a)
        edge[1:3] = [1,o]
        after["last_batch"]["visits"].append(dict(action=a,root_return=o,before=[0,0.],after=[1,o]))
    trace = {}
    for arm in PAIR_ARMS:
        ctrl = Controller(model,q["seed"],arm)
        request = ctrl(initial)
        p = model.predict(pair_features(initial,q["seed"],pair),ctrl.mode)
        buy = arm.startswith("FIXED") or (arm.startswith("KG") and p["gain"]>PRICE)
        assert ("actions" in request) == buy
        if buy:
            assert tuple(request["actions"]) == pair
            move = ctrl(after)["move"]
            assert move == pair[int(model.condition(pair_features(initial,q["seed"],pair),
                                    [v["root_return"] for v in after["last_batch"]["visits"]],ctrl.mode)>0.)]
        else:
            assert request["move"] == pair[int(p["m"]>0.)]
        trace[arm] = ctrl.events
    for field in ("root_return","action","after","before","order","n","k4"):
        ctrl = Controller(model,q["seed"],"FIXED_FULL")
        ctrl(initial)
        bad = copy.deepcopy(after)
        v = bad["last_batch"]["visits"][0]
        if field == "order": bad["last_batch"]["actions"].reverse()
        elif field == "n": next(e for e in bad["edges"] if e[0]==pair[0])[1] = 2
        elif field == "k4": bad["k"] = 4
        else: v[field] = {"root_return":2,"action":pair[1],"after":[2,0.],"before":[1,0.]}[field]
        try: ctrl(bad)
        except ValueError: pass
        else: raise AssertionError("invalid receipt accepted: "+field)
    only = copy.deepcopy(initial)
    only["safe"] = [pair[0]]
    fallback = Controller(model,q["seed"],"FIXED_FULL")
    assert fallback(only) == {"move":pair[0]} and fallback.events[0]["bypass_reason"]
    tie = copy.deepcopy(initial)
    for e in tie["edges"]: e[3] = 1.
    bounds = {a:(l,u) for a,l,u in tie["bounds"]}
    assert choose_pair(tie) == tuple(sorted(a for a in tie["safe"] if bounds[a][0]<bounds[a][1])[:2])
    eigen = {mode:float(np.linalg.eigvalsh(model.modes[mode]["cov"])[0]) for mode in ("FULL","ADD")}
    assert min(eigen.values()) > 0.
    report = dict(status="pass_scoped", source_sha256=sources, model_sha256=sha(MOD),
                  fit_sha256=sha(D/"PAIR_FIT102.json"), theory_checks_sha256=sha(D/"THEORY_CHECKS102.json"),
                  direct_real_pairs=len(X), mode_pairs=2*len(X), mp_digits=mp.mp.dps, max_abs_error=dict(maxerr),
                  atol=ATOL, rtol=RTOL, model_eigen_min=eigen, near_strict_gate=near,
                  historical_callback_fixture=dict(seed=q["seed"],history=q["history"], events=trace),
                  negative_receipts_rejected=["root_return","action","after","before","order","n","k4"],
                  checks=["new-context variance","exact feature tie, equal-return posterior tie","pair sort by action ID under equal priors",
                          "single eligible bypass","Gaussian s=0 and uncorrelated observation","full/partition finite reference",
                          "40+ digit high-precision strict gate on real rows, 0-50 sigma tails, and near price",
                          "serialized historical callback trace; synthetic k2 envelope with logged actual historical returns"],
                  evaluator_calls=0, historical_only=True, fresh_strength_credit=0,
                  prior_defect="R06/source contract: old terminal readout had no forced-information purchase; no fabricated failing native run.")
    write(D/"PAIR_VERIFY102.json",report)
    print("verify",sha(D/"PAIR_VERIFY102.json"),"pairs",len(X),"max absolute error",max(maxerr.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["fit","verify"])
    args = parser.parse_args()
    CAL.mkdir(parents=True,exist_ok=True)
    {"fit":fit,"verify":verify}[args.operation]()
