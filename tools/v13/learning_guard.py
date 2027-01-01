"""QUARTZ learning contracts. Never substitute the unfiltered pool on exhaustion."""

from collections import defaultdict
import math
import random
from statistics import fmean

FAMILIES = ("tictactoe", "othello", "connect4", "hex", "chess", "gomoku", "go")


class LearningHold(ValueError):
    """No valid learning comparison exists for this attempt."""


def panel_design(k: int) -> dict:
    """Minimum panel count for the sign component, Bonferroni power at 0.8.

    The 16 endpoints are the 7 families plus their macro, for MSE and CE.
    This does not certify power of the additional positive mean requirement.
    """
    if type(k) is not int or k < 1:
        raise ValueError("expected positive attempt index")
    denominator = 40 * k * (k + 1)
    for n in range(1, 1025):
        tail = 0
        for w in range(n, -1, -1):
            tail += math.comb(n, w)
            if tail * denominator > 2**n:
                break
        cutoff = w + 1
        # Exact upper tail at 4/5. The failure budget is 1/80 per endpoint.
        prob = sum(math.comb(n, i) * 4**i for i in range(cutoff, n + 1))
        if 80 * prob >= 79 * 5**n:
            return {
                "alpha": 1 / denominator,
                "min_all_wins": (denominator - 1).bit_length(),
                "planned_panels": n,
                "critical_wins": cutoff,
                "endpoint_power": prob / 5**n,
                "sign_power_lower": 1 - 16 * ((5**n - prob) / 5**n),
            }
    raise LearningHold("sign design exceeds 1024 panels")


def learning_claim(fits, k, n, left, right):
    """Joint test over both losses, all families and both macro losses.

    left, right are (arm, mode). Average paired initializations inside panels.
    """
    design = panel_design(k)
    if not 0 < n or left == right:
        raise LearningHold("invalid contrast")
    data = defaultdict(dict)
    for fit in fits:
        arm = fit["arm"], fit["mode"]
        if fit["denominator"] != "matched_rows" or arm not in (left, right):
            continue
        key = fit["panel"], arm
        seed = fit["seed"]
        if seed in data[key]:
            raise LearningHold("duplicate panel initialization")
        data[key][seed] = fit["metrics"]
    if set(data) != {(p, a) for p in range(n) for a in (left, right)}:
        raise LearningHold("incomplete panel grid")
    effects = defaultdict(list)
    seen = set()
    for p in range(n):
        a, b = data[p, left], data[p, right]
        if len(a) != 2 or a.keys() != b.keys() or seen.intersection(a):
            raise LearningHold("unpaired or reused panel initialization")
        seen.update(a)
        for loss in ("mse", "ce"):
            ds = []
            for family in FAMILIES:
                values = [
                    f[seed]["family_" + loss][family]
                    for f in (a, b)
                    for seed in sorted(a)
                ]
                if not all(math.isfinite(z) and z >= 0 for z in values):
                    raise LearningHold("invalid loss")
                delta = fmean(values[:2]) - fmean(values[2:])
                effects[loss + "/" + family].append(delta)
                ds.append(delta)
            effects[loss + "/macro"].append(fmean(ds))
    claims = {}
    for name, vals in effects.items():
        wins = sum(x > 0 for x in vals)
        pvalue = sum(math.comb(n, i) for i in range(wins, n + 1)) / 2**n
        claims[name] = {
            "wins": wins,
            "mean_delta": fmean(vals),
            "p": pvalue,
            "pass": pvalue <= design["alpha"] and fmean(vals) > 0,
        }
    if n < design["planned_panels"]:
        status = "UNRESOLVED_UNDERPOWERED"
    else:
        status = (
            "SUPPORTED"
            if all(row["pass"] for row in claims.values())
            else "NOT_SUPPORTED"
        )
    return {"design": design, "endpoints": claims, "status": status}


def _key(lane, row):
    from tools.v13.train_adapter import exact_rules_state_key
    from tools.quartz174.split import symmetry_orbit_key_v174

    if row["lane"] != lane:
        raise LearningHold(f"{lane}: wrong lane")
    return exact_rules_state_key(lane, row), symmetry_orbit_key_v174(lane, row)


class Exclusion:
    """A frozen opponent split. Round-trip validate the selected training rows."""

    def __init__(self, lane, rows):
        if not rows:
            raise LearningHold(f"{lane}: missing reference")
        self.lane = lane
        self.exact, self.sym, self.openings = set(), set(), set()
        for row in rows:
            exact, orbit = _key(lane, row)
            self.exact.add(exact)
            self.sym.add(orbit)
            if row.get("opening_hash"):
                self.openings.add(row["opening_hash"])

    def conflict(self, row):
        exact, orbit = _key(self.lane, row)
        if exact in self.exact:
            return "exact"
        if orbit in self.sym:
            return "orbit"
        if row.get("opening_hash") in self.openings:
            return "opening"
        return None

    def select(self, games):
        selected, drops = [], {"exact": 0, "orbit": 0, "opening": 0}
        for game in games:
            if not game:
                raise LearningHold(f"{self.lane}: missing game")
            for row in game:
                why = self.conflict(row)
                if why:
                    drops[why] += 1
                    break
            else:
                selected.append(game)
        if not selected:
            raise LearningHold(f"{self.lane}: exhausted whole-game pool {drops}")
        return selected, dict(
            lane=self.lane,
            input_games=len(games),
            kept_games=len(selected),
            dropped=drops,
        )

    def batch(self, rows, build):
        from tools.quartz174.split import validate_rows_strict_v174

        validate_rows_strict_v174(self.lane, rows)
        for row in rows:
            why = self.conflict(row)
            if why:
                raise LearningHold(f"{self.lane}: {why} in final batch")
            policy = row["visit_probs"]
            if (
                not policy
                or len(dict(policy)) != len(policy)
                or any(
                    a not in row["legal"] or not math.isfinite(p) or p < 0
                    for a, p in policy
                )
                or not math.isclose(math.fsum(p for a, p in policy), 1.0, abs_tol=1e-3)
            ):
                raise LearningHold(f"{self.lane}: invalid policy")
            if row["terminal_z"] != row["z"]:
                raise LearningHold(f"{self.lane}: conflicting value targets")
        return build(rows)


def opening_pools(encoder, binary, lanes, stage):
    """Partition frozen legal opening orbits before scoring; two arms share each draw.

    The legacy generator erased every chess prefix. Keep both action indices
    for the planes encoder and the corresponding UCI strings for the server.
    """
    from tools.quartz174.split import symmetry_orbit_key_v174
    from tools.v13.client_v13 import PersistentServerV13
    from contextlib import closing

    base_stage = stage.split("_", 1)[0]
    index = ("L02", "L03", "L04").index(base_stage)
    banks = {"eval": {}, "train": {}}
    with closing(
        PersistentServerV13(binary, env={"QUARTZ_V12_RULES_PROBE": "1"})
    ) as probe:
        for lane in lanes:
            depth = (3 if lane == "tictactoe" else 6) + index
            rng = random.Random(f"quartz/learning/v2/{stage}/{lane}")
            unique = {}
            for _ in range(4096):
                ids, names = [], []
                state = encoder.read(lane, ids)
                for _ply in range(depth):
                    if state["finished"] or not state["legal"]:
                        break
                    action = rng.choice(state["legal"])
                    if lane == "chess":
                        actions = probe.send(
                            {
                                "cmd": "move",
                                "game": lane,
                                "moves": names,
                                "diagnostic_legal_only": True,
                            }
                        )["response"]["actions"]
                        names.append(dict(actions)[action][1])
                    ids.append(action)
                    state = encoder.read(lane, ids)
                if len(ids) != depth or state["finished"] or not state["legal"]:
                    continue
                key = symmetry_orbit_key_v174(lane, state)
                unique.setdefault(
                    key,
                    {
                        "moves": names if lane == "chess" else ids,
                        "indices": ids,
                        "opening_hash": key[2],
                        "open_plies": depth,
                    },
                )
                if len(unique) == 32:
                    break
            if len(unique) != 32:
                raise LearningHold(
                    f"{lane}: {len(unique)} legal opening orbits, 32 required"
                )
            items = list(unique.values())
            rng.shuffle(items)
            banks["eval"][lane] = items[:16]
            banks["train"][lane] = items[16:]
    return banks


def sample_pool(pools, role, n, seed):
    if role not in ("eval", "train") or not 0 < n <= 16:
        raise LearningHold("invalid opening sample")
    return {
        lane: random.Random(f"{seed}/{lane}").sample(values, n)
        for lane, values in pools[role].items()
    }


def balanced_eval(lane, sources, prior):
    """Freeze a nonempty, source-balanced evaluation set before fitting."""
    forbid = Exclusion(lane, prior)
    choices = [forbid.select(games)[0] for games in sources]
    count = min(map(len, choices))
    rows = []
    for games in choices:
        picked = [r for game in games[:count] for r in game]
        forbid.batch(picked, rows.extend)
    return rows


def evaluation_weights(rows):
    """Each source receives equal mass, then each game, then its rows."""
    by_arm = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        by_arm[row["arm"]][row["game_id"]].append(i)
    if not by_arm:
        raise LearningHold("empty evaluation set")
    out = []
    for metric in ("mse", "ce"):
        weights = [0.0] * len(rows)
        for arm, games in by_arm.items():
            active = []
            for indices in games.values():
                flags = {rows[i]["finished"] for i in indices}
                if len(flags) != 1:
                    raise LearningHold("inconsistent completion within game")
                if metric == "ce" or True in flags:
                    active.append(indices)
            if not active:
                raise LearningHold(f"no {metric} target for source {arm}")
            for indices in active:
                for i in indices:
                    weights[i] = 1 / (len(by_arm) * len(active) * len(indices))
        out.append(weights)
    return out


def flatten(games):
    return [row for game in games for row in game]


def replay_archived(raw):
    """Repeat the new whole-game filter against the old, frozen evaluation data.

    This diagnostic never fits a model and excludes all archived attempts from
    promotion. Counts refer to the original training pool before row matching.
    """
    import hashlib
    import json
    from collections import Counter
    from tools.v13.l02_architectures import ALL_LANES, load_panel_gz

    report = {}
    for name, count in (("L02_a4", 12), ("L03_a9", 10)):
        paths = sorted((raw / name / "data").glob("*.jsonl.gz"))
        if len(paths) != count or sum("eval" in p.name for p in paths) != 2:
            raise LearningHold(f"{name}: missing files")
        for path in paths:
            meta = path.with_name(path.name.removesuffix(".jsonl.gz") + ".meta.json")
            with path.open("rb") as stream:
                if (
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    != json.loads(meta.read_text())["data_sha256"]
                ):
                    raise LearningHold(f"{path.name}: manifest mismatch")
        ev = [load_panel_gz(p) for p in paths if "eval" in p.name]
        guards = {l: Exclusion(l, flatten(ev[0][l] + ev[1][l])) for l in ALL_LANES}
        holds = Counter()
        cells = kept = size = 0
        for path in paths:
            if "eval" in path.name:
                continue
            data = load_panel_gz(path)
            for lane in ALL_LANES:
                cells += 1
                try:
                    clean, _ = guards[lane].select(data[lane])
                except LearningHold as exc:
                    if "exhausted whole-game pool" not in str(exc):
                        raise
                    holds[lane] += 1
                    continue
                size += guards[lane].batch(flatten(clean), len)
                kept += 1
        report[name] = {
            "cells": cells,
            "passed_cells": kept,
            "checked_rows": size,
            "files_checked": count,
            "exhausted_by_lane": dict(holds),
            "use": "historical_diagnostic_only",
        }
    return report


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=replay_archived.__doc__)
    parser.add_argument("raw", type=Path)
    print(
        json.dumps(replay_archived(parser.parse_args().raw), indent=2, sort_keys=True)
    )
