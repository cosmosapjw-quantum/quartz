#!/usr/bin/env python3
"""Independent A2 regression: pure in-memory receipts, no fits/games/credits.

Runs the original and current build_credits functions unmodified. Only their
I/O providers are replaced. Analyzer macro/bounds/game_summary and research
family/cost_specs/game_specs are compiled directly from the local source AST;
no scientific module is imported. The mandatory 3680/230/506 population is
synthetic and minimal in fields. No file below RUN or any harness is written.

Run: PYTHONDONTWRITEBYTECODE=1 python proof_agent/test_credit_reconcile155.py
The original credit source was read without execution from C06-era remote
docs and is pinned to SHA256 16081529... below. It is retained here to make
the old-accepts/new-rejects witness independently repeatable.
"""

import ast
import collections
import copy
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import statistics
import sys
import traceback
import types
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BUILD = HERE if (HERE / "credit155.py").is_file() else HERE.parent
OLD_SHA = "1608152905501d5fc581eadaa2cd4d46d157125601bb9b7670830d2f211a69ed"
CURRENT_SHA_PIN = "533f3ed4f6d9a07482750d9fbe3f2c589c5ead12a6dae4b985cf1e477bf5906a"
OLD_CREDIT_SOURCE = r'''"""Apply the frozen evidence scores exactly once, retaining raw identities."""
import hashlib
import json
import math
from pathlib import Path

from common155 import D, RUN, read, write, sha
import harness155 as H


def context(plan, kind, resource, comparison):
    return {key: plan[key] for key in ('plan_sha256', 'binary_sha256', 'panel_sha256', 'scoring_sha256')} | {
        'kind': kind, 'resource_estimand': resource, 'comparison': comparison}


def build_credits():
    results = read(D / 'RESULTS155.json')
    plan = read(D / 'PLAN155.json')
    assert results['windows'] == 2 and results['cost_cells'] == 3680
    assert results['training']['fits'] == 230 and results['native_game_total'] == 506
    plan['plan_sha256'] = sha(D / 'PLAN155.json')
    assert plan['scoring_sha256'] == sha(D / 'NUMERICS155.md')
    for key in ('plan_sha256', 'binary_sha256', 'panel_sha256'):
        assert results[key] == plan[key]
    cost_pairs = read(D / 'COST_PAIRS155_ALL.json')
    learning_pairs = read(D / 'LEARNING_PAIRS155_ALL.json')
    proposals = []
    # These IDs designate implemented composite routes. They do not identify
    # the isolated causal contribution of every component within those routes.
    route = {'M/F': 'N155-C01', 'G/F': 'N155-C02', 'C/F': 'N155-C03', 'D/G': 'N155-C07', 'P/G': 'N155-R07', 'P/D': 'N155-R07'}
    for resource in ('fixed_logical', 'cpu'):
        for comparison in ('M/F', 'G/F', 'C/F'):
            rows = [p for p in cost_pairs if p['resource'] == resource and p['comparison'] == comparison]
            assert len(rows) == 368
            raw = {}
            for row in rows:
                for role, key in (('base', 'base_id'), ('candidate', 'candidate_id')):
                    identity = row[key]
                    digest = row['raw_sha256'][role]
                    assert sha(RUN / 'cost155' / (identity + '.json')) == digest
                    assert results['raw_cost_sha256'][identity] == digest
                    assert identity not in raw or raw[identity] == digest
                    raw[identity] = digest
            assert len(raw) == 736
            aggregate = results['cost'][resource][comparison]
            proposals.append(dict(candidate=route[comparison],
                context=context(plan, 'cost', resource + ':full_native_wait4_plus_client_cpu', comparison),
                raw_id_map=raw, artifact=str(D / 'COST_PAIRS155_ALL.json'), score=-aggregate['macro'],
                metrics={'macro_log2_cpu_ratio': aggregate['macro'],
                         'macro_cpu_geomean_ratio': aggregate['macro_cpu_geomean_ratio'],
                         'windows': aggregate['windows'], 'pair_count': len(rows),
                         'pair_id_sha256': {r['id']: r['pair_sha256'] for r in rows}}))
    for comparison in ('M/F', 'G/F', 'D/G', 'P/G'):
        rows = [p for p in learning_pairs if p['comparison'] == comparison]
        assert len(rows) == 46
        raw = {}
        candidate, baseline = comparison.split('/')
        for row in rows:
            for role, label in (('candidate', candidate), ('baseline', baseline)):
                identity = f"fit:{row['lane']}:{row['seed']}:{label}"
                path = RUN / 'learning155/models' / row['lane'] / str(row['seed']) / (label + '.fit.json')
                assert sha(path) == row['raw_sha256'][role]
                raw[identity] = sha(path)
        aggregate = results['training']['comparisons'][comparison]
        proposals.append(dict(candidate=route[comparison],
            context=context(plan, 'learning', 'heldout_common_reference_CE_plus_MSE', comparison),
            raw_id_map=raw, artifact=str(D / 'LEARNING_PAIRS155_ALL.json'),
            score=aggregate['base_CE_MSE_improvement']['macro'],
            metrics={'pair_count': len(rows), 'aliases': aggregate['aliases'],
                     'base_CE_MSE_improvement': aggregate['base_CE_MSE_improvement'],
                     'hinge_improvement_not_extra_credit': aggregate['hinge_improvement'],
                     'proxy_regret_improvement_not_extra_credit': aggregate['proxy_regret_improvement']}))
    games = [read(path) for path in sorted((RUN / 'learning155/games').glob('*.json'))]
    assert len(games) == 506
    for kind, comparisons in (('search', ('M/F', 'G/F', 'C/F')), ('weight', ('M/F', 'G/F', 'D/G', 'P/D'))):
        for comparison in comparisons:
            rows = [g for g in games if g['spec']['kind'] == kind and g['spec']['comparison'] == comparison]
            raw = {}
            for row in rows:
                path = RUN / 'learning155/games' / (row['spec']['id'] + '.json')
                digest = sha(path)
                assert results['raw_game_sha256'][row['spec']['id']] == digest
                raw[row['spec']['id']] = digest
            aggregate = results['native_games'][kind][comparison]
            lo, hi = aggregate['macro_completion_interval']
            score = lo if lo > 0 else hi if hi < 0 else 0.
            proposals.append(dict(candidate=route[comparison],
                context=context(plan, 'strength', 'native_' + kind + ':nominal16_completion_interval', comparison),
                raw_id_map=raw, artifact=str(D / 'RESULTS155.json'), score=score,
                metrics={'macro_completion_interval': [lo, hi],
                         'eligible': aggregate['eligible'], 'planned': aggregate['all'],
                         'alias_null_controls': aggregate['alias_null_controls'],
                         'status': 'descriptive identification interval, not a confidence interval'}))
    assert len(proposals) == 17
    return proposals


def apply():
    proposals = build_credits()
    mapping_note = {
        'schema': 'origin155_explicit_allocation_mapping/v1',
        'score_rules_frozen_before_science': True,
        'mapping_status': 'Mapping frozen in NUMERICS155 at C03 before scientific outcomes; composite allocation routes, not isolated component causal effects.',
        'route_mapping': {'M/F': 'N155-C01', 'G/F': 'N155-C02', 'C/F': 'N155-C03', 'D/G': 'N155-C07', 'P/G': 'N155-R07', 'P/D': 'N155-R07'},
        'excluded_from_increment_but_preserved': ['Z/F paid null control','G/M and G/C overlapping cost contrasts','P/D overlapping learning contrast','external absolute opponent outcomes','hinge/proxy as extra learning credit'],
        'dependence': 'Shared F/G baselines, repeated windows, openings, reference models and source roots induce dependence. Component count is not independent sample size. Empirical increments are exploratory allocation weights, not probabilities or evidence of significance.',
        'credits': proposals}
    proposal_path = D / 'CREDIT_PLAN155.json'
    if proposal_path.exists():
        assert read(proposal_path) == mapping_note, 'existing credit plan differs'
    else:
        write(proposal_path, mapping_note)
    initial_path = D / 'harness_snapshots/C08_before_empirical.json'
    if not initial_path.exists():
        write(initial_path, read(H.PATH))
    events = []
    for proposal in proposals:
        h = read(H.PATH)
        matches = [(eid, e) for eid, e in h['evidence'].items()
                   if e['kind'] == 'empirical' and e['context'] == proposal['context']]
        if matches:
            assert len(matches) == 1
            eid, e = matches[0]
            assert e['candidate'] == proposal['candidate'] and e['raw_id_sha_map'] == proposal['raw_id_map']
            assert e['score'] == max(-1., min(1., proposal['score']))
            assert e['artifact_sha256'] == sha(proposal['artifact'])
            events.append({'evidence': eid, 'candidate': e['candidate'], 'score': e['score'], 'reused_exact_credit': True})
            continue
        eid = H.credit(**proposal)
        events.append({'evidence': eid, 'candidate': proposal['candidate'], 'score': proposal['score'], 'reused_exact_credit': False})
    final = read(H.PATH)
    empirical = [e for e in final['evidence'].values() if e['kind'] == 'empirical']
    assert len(empirical) == len(proposals)
    write(D / 'harness_snapshots/C08_after_empirical.json', final)
    receipt = {'schema': 'origin155_credit_receipt/v1', 'status': 'implementation_verified',
               'script_sha256': sha(__file__), 'credit_plan_sha256': sha(proposal_path),
               'before_sha256': sha(initial_path), 'after_sha256': sha(H.PATH),
               'empirical_events': len(empirical), 'context_locked_components': len(final['components']),
               'events': events, 'weights': {k: {'log_priority': v['log_priority'], 'proposal_weight': v['proposal_weight']}
                                           for k, v in final['candidates'].items()}}
    write(D / 'CREDIT_RECEIPT155.json', receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k != 'weights'}, sort_keys=True), flush=True)
    return receipt


if __name__ == '__main__':
    apply()
'''
CURRENT_SOURCE = (BUILD / "credit155.py").read_bytes()
ANALYZER_SOURCE = (BUILD / "analyze155.py").read_bytes()
RESEARCH_SOURCE = (BUILD / "research155.py").read_bytes()
RECONCILER_PATH = BUILD / "reconcile_fit155.py"
if not RECONCILER_PATH.is_file():
    RECONCILER_PATH = BUILD / "reconcile_agent/reconcile_fit155.py"
RECONCILER_SOURCE = RECONCILER_PATH.read_bytes()
NUMERICS_SOURCE = (BUILD / "NUMERICS155.md").read_bytes()
LANES = [
    "chess",
    "chess960",
    "go13_cn",
    "go13_jp",
    "go13_kr",
    "go19_cn",
    "go19_jp",
    "go19_kr",
    "go5_cn",
    "go9_cn",
    "go9_jp",
    "go9_kr",
    "gomoku15_caro",
    "gomoku15_free",
    "gomoku15_omok",
    "gomoku15_renju",
    "gomoku15_std",
    "gomoku7",
    "gomoku9",
    "gravity_connect4",
    "hex5",
    "rapfi15",
    "tictactoe",
]
OBSERVATIONS = []


def digest(data):
    return hashlib.sha256(data).hexdigest()


assert digest(OLD_CREDIT_SOURCE.encode()) == OLD_SHA
assert digest(CURRENT_SOURCE) == CURRENT_SHA_PIN


def compile_selected(source, filename, functions, constants=(), namespace=None):
    tree = ast.parse(source, filename)
    selected = []
    for node in tree.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in functions
        ):
            assert not node.decorator_list, "Only pure undecorated fixture helpers"
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in constants
            for target in node.targets
        ):
            ast.literal_eval(node.value)
            selected.append(node)
    assert {node.name for node in selected if isinstance(node, ast.FunctionDef)} == set(
        functions
    )
    target = {} if namespace is None else namespace
    exec(compile(ast.Module(body=selected, type_ignores=[]), filename, "exec"), target)
    return target


class VirtualPath(PurePosixPath):
    files = {}

    def glob(self, pattern):
        assert pattern == "*.json"
        return iter(
            sorted(
                VirtualPath(key)
                for key in self.files
                if VirtualPath(key).parent == self
                and VirtualPath(key).suffix == ".json"
            )
        )


D = VirtualPath("/synthetic155/docs")
RUN = VirtualPath("/synthetic155/RUN")


def forbidden_write(*args, **kwargs):
    raise AssertionError("This regression must not write files or apply credits")


class Fixture:
    def __init__(self):
        self.files = {}
        self.R = types.ModuleType("research155")
        self.R.__file__ = str(BUILD / "research155.py")
        compile_selected(
            RESEARCH_SOURCE,
            self.R.__file__,
            {"family", "cost_specs", "game_specs"},
            {"FAMILIES", "SEEDS", "ARMS", "LABELS"},
            self.R.__dict__,
        )
        self.R.lanes = lambda: list(LANES)
        self.R.roots = lambda lane, split: [
            {
                "synthetic_fixture": True,
                "lane": lane,
                "split": split,
                "history": [],
                "initial_options": {},
            }
        ]
        self.A = types.ModuleType("analyze155")
        self.A.__file__ = str(BUILD / "analyze155.py")
        self.A.__dict__.update(
            R=self.R,
            collections=collections,
            statistics=statistics,
        )
        compile_selected(
            ANALYZER_SOURCE,
            self.A.__file__,
            {"macro", "bounds", "game_summary"},
            namespace=self.A.__dict__,
        )
        self.put(self.A.__file__, ANALYZER_SOURCE)
        self.put(D / "reconcile_fit155.py", RECONCILER_SOURCE)
        self.put(D / "NUMERICS155.md", NUMERICS_SOURCE)
        plan = {
            "binary_sha256": digest(b"synthetic-binary-no-execution"),
            "panel_sha256": digest(b"synthetic-panel-no-scientific-roots"),
            "scoring_sha256": self.sha(D / "NUMERICS155.md"),
            "lanes": LANES,
            "seeds": list(self.R.SEEDS),
            "cost": {
                "contexts": [
                    "repeat_root",
                    "forward_descendant",
                    "trained_epoch",
                    "repeat8",
                ],
                "caps": [16, 32],
                "resource_modes": ["fixed_logical", "cpu"],
            },
        }
        self.put(D / "PLAN155.json", plan)
        plan_sha = self.sha(D / "PLAN155.json")
        cost_raw, grid = {}, {}
        totals = {"F": 1000, "M": 800, "G": 900, "C": 1100, "Z": 1050}
        for window in (0, 1):
            for spec in self.R.cost_specs(window):
                cell = {
                    "status": "completed",
                    "cell": spec,
                    "plan_sha256": plan_sha,
                    "binary_sha256": plan["binary_sha256"],
                    "native_process": {
                        "exit_code": 0,
                        "cpu_ns": totals[spec["arm"]] - 100,
                    },
                    "client_cpu_ns": 100,
                    "allin_cpu_ns": totals[spec["arm"]],
                }
                path = RUN / "cost155" / (spec["id"] + ".json")
                self.put(path, cell)
                cost_raw[spec["id"]] = self.sha(path)
                grid[
                    tuple(
                        spec[key]
                        for key in (
                            "window",
                            "lane",
                            "context",
                            "cap",
                            "resource",
                            "arm",
                        )
                    )
                ] = cell
        pairs = []
        comparisons = ("M/F", "G/F", "C/F", "Z/F", "G/M", "G/C")
        for window in (0, 1):
            for lane in LANES:
                for context in plan["cost"]["contexts"]:
                    for cap in plan["cost"]["caps"]:
                        for resource in plan["cost"]["resource_modes"]:
                            for comparison in comparisons:
                                a, b = comparison.split("/")
                                aa = grid[window, lane, context, cap, resource, a]
                                bb = grid[window, lane, context, cap, resource, b]
                                raw_sha = {
                                    "base": cost_raw[bb["cell"]["id"]],
                                    "candidate": cost_raw[aa["cell"]["id"]],
                                }
                                ratio = aa["allin_cpu_ns"] / bb["allin_cpu_ns"]
                                pairs.append(
                                    {
                                        "id": f"{window}|{lane}|{context}|{cap}|{resource}|{comparison}",
                                        "window": window,
                                        "lane": lane,
                                        "family": self.R.family(lane),
                                        "context": context,
                                        "cap": cap,
                                        "resource": resource,
                                        "comparison": comparison,
                                        "base_id": bb["cell"]["id"],
                                        "candidate_id": aa["cell"]["id"],
                                        "raw_sha256": raw_sha,
                                        "pair_sha256": digest(
                                            json.dumps(raw_sha, sort_keys=True).encode()
                                        ),
                                        "cpu_ratio": ratio,
                                        "log2_cpu_ratio": math.log2(ratio),
                                    }
                                )
        self.put(D / "COST_PAIRS155_ALL.json", pairs)
        cost = {}
        for resource in plan["cost"]["resource_modes"]:
            cost[resource] = {}
            for comparison in comparisons:
                rows = [
                    row
                    for row in pairs
                    if row["resource"] == resource and row["comparison"] == comparison
                ]
                value = self.A.macro(rows, "log2_cpu_ratio")
                value["macro_cpu_geomean_ratio"] = 2 ** value["macro"]
                value["windows"] = {
                    str(w): 2
                    ** self.A.macro(
                        [row for row in rows if row["window"] == w], "log2_cpu_ratio"
                    )["macro"]
                    for w in (0, 1)
                }
                cost[resource][comparison] = value
        fits = {}
        losses = {"F": 1.0, "M": 0.9, "G": 0.8, "D": 0.75, "P": 0.7}
        for lane in LANES:
            for seed in self.R.SEEDS:
                for label in self.R.LABELS:
                    value = losses[label]
                    record = {
                        "status": "completed",
                        "lane": lane,
                        "seed": seed,
                        "arm": label,
                        "plan_sha256": plan_sha,
                        "final_sha256": digest(
                            f"synthetic-model:{lane}:{seed}:{label}".encode()
                        ),
                        "heldout_reference": {
                            "test": {
                                "loss": value,
                                "hinge_excess": value / 2,
                                "raw_class_worst_member_proxy_regret": value / 3,
                            }
                        },
                    }
                    path = (
                        RUN
                        / "learning155/models"
                        / lane
                        / str(seed)
                        / (label + ".fit.json")
                    )
                    self.put(path, record)
                    fits[lane, seed, label] = (record, self.sha(path))
        learning = []
        learning_comparisons = ("M/F", "G/F", "D/G", "P/G", "P/D")
        metrics = {
            "base_CE_MSE_improvement": "loss",
            "hinge_improvement": "hinge_excess",
            "proxy_regret_improvement": "raw_class_worst_member_proxy_regret",
        }
        for lane in LANES:
            for seed in self.R.SEEDS:
                for comparison in learning_comparisons:
                    a, b = comparison.split("/")
                    aa, a_sha = fits[lane, seed, a]
                    bb, b_sha = fits[lane, seed, b]
                    row = {
                        "id": f"{lane}|{seed}|{comparison}",
                        "lane": lane,
                        "family": self.R.family(lane),
                        "seed": seed,
                        "comparison": comparison,
                        "alias": aa["final_sha256"] == bb["final_sha256"],
                        "raw_sha256": {"candidate": a_sha, "baseline": b_sha},
                    }
                    row.update(
                        {
                            metric: bb["heldout_reference"]["test"][raw_metric]
                            - aa["heldout_reference"]["test"][raw_metric]
                            for metric, raw_metric in metrics.items()
                        }
                    )
                    learning.append(row)
        self.put(D / "LEARNING_PAIRS155_ALL.json", learning)
        learning_summary = {}
        for comparison in learning_comparisons:
            rows = [row for row in learning if row["comparison"] == comparison]
            learning_summary[comparison] = {
                metric: self.A.macro(rows, metric) for metric in metrics
            } | {"aliases": sum(row["alias"] for row in rows)}
        games, game_raw = [], {}
        for spec in self.R.game_specs():
            game = {
                "spec": spec,
                "plan_sha256": plan_sha,
                "status": "completed",
                "strength_credit_eligible": True,
                "candidate_outcome": 0,
                "overlap_encounters": [],
            }
            path = RUN / "learning155/games" / (spec["id"] + ".json")
            self.put(path, game)
            game_raw[spec["id"]] = self.sha(path)
            games.append(game)
        game_summary = {}
        for kind, contrasts in (
            ("search", ("M/F", "G/F", "C/F")),
            ("weight", ("M/F", "G/F", "D/G", "P/D")),
        ):
            game_summary[kind] = {
                comparison: self.A.game_summary(
                    [
                        game
                        for game in games
                        if game["spec"]["kind"] == kind
                        and game["spec"]["comparison"] == comparison
                    ]
                )
                for comparison in contrasts
            }
        self.put(
            D / "RESULTS155.json",
            {
                "windows": 2,
                "cost_cells": len(cost_raw),
                "native_game_total": len(games),
                "training": {"fits": len(fits), "comparisons": learning_summary},
                "analyzer_sha256": self.sha(self.A.__file__),
                "reconciler_sha256": self.sha(D / "reconcile_fit155.py"),
                "plan_sha256": plan_sha,
                "binary_sha256": plan["binary_sha256"],
                "panel_sha256": plan["panel_sha256"],
                "cost": cost,
                "native_games": game_summary,
                "raw_cost_sha256": cost_raw,
                "raw_game_sha256": game_raw,
            },
        )
        assert len(cost_raw) == 3680 and len(fits) == 230 and len(games) == 506

    def put(self, path, value):
        self.files[str(path)] = value

    def read(self, path):
        return copy.deepcopy(self.files[str(path)])

    def sha(self, path):
        value = self.files[str(path)]
        data = (
            value
            if isinstance(value, bytes)
            else json.dumps(
                value, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        )
        return digest(data)

    def raw_hashes(self):
        return {
            key: self.sha(key) for key in self.files if key.startswith(str(RUN) + "/")
        }

    def build(self, source):
        common = types.ModuleType("common155")
        common.__dict__.update(
            D=D, RUN=RUN, read=self.read, sha=self.sha, write=forbidden_write
        )
        harness = types.ModuleType("harness155")
        harness.credit = forbidden_write
        harness.PATH = D / "forbidden-harness.json"
        VirtualPath.files = self.files
        module = types.ModuleType("reviewed_credit155")
        module.__file__ = str(BUILD / "credit155.py")
        with patch.dict(
            sys.modules,
            {
                "common155": common,
                "harness155": harness,
                "analyze155": self.A,
                "research155": self.R,
            },
        ):
            exec(compile(source, module.__file__, "exec"), module.__dict__)
            return module.build_credits()


class CreditReconciliationRegression(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()

    def expect_numeric_rejection(self):
        try:
            self.fx.build(CURRENT_SOURCE)
        except AssertionError as caught:
            frames = traceback.extract_tb(caught.__traceback__)
            self.assertIn("same_number", [frame.name for frame in frames])
            self.assertTrue(caught.args)
            return repr(caught.args)
        self.fail("The modified numeric record was accepted")

    def test_00_unmodified_full_population_and_semantic_context(self):
        before = self.fx.raw_hashes()
        old = self.fx.build(OLD_CREDIT_SOURCE)
        new = self.fx.build(CURRENT_SOURCE)
        self.assertEqual(len(old), 17)
        self.assertEqual(len(new), 17)
        self.assertEqual(sum(len(p["raw_id_map"]) for p in new), 5290)
        self.assertEqual([p["context"] for p in old], [p["context"] for p in new])
        self.assertEqual([p["score"] for p in old], [p["score"] for p in new])
        for proposal in new:
            self.assertEqual(
                proposal["metrics"]["score_source"]["results_sha256"],
                self.fx.sha(D / "RESULTS155.json"),
            )
            self.assertEqual(
                proposal["metrics"]["score_source"]["analyzer_sha256"],
                digest(ANALYZER_SOURCE),
            )
            self.assertEqual(
                proposal["metrics"]["score_source"]["reconciler_sha256"],
                digest(RECONCILER_SOURCE),
            )
        self.assertEqual(before, self.fx.raw_hashes())
        OBSERVATIONS.append(
            {
                "case": "unmodified",
                "old": "accepted",
                "new": "accepted",
                "contexts": 17,
                "components": 5290,
                "same_scores_and_contexts": True,
            }
        )

    def test_01_results_scalar_tamper_raw_hashes_unchanged(self):
        before = self.fx.raw_hashes()
        baseline = self.fx.build(OLD_CREDIT_SOURCE)[0]["score"]
        self.fx.files[str(D / "RESULTS155.json")]["cost"]["fixed_logical"]["M/F"][
            "macro"
        ] += 0.125
        old = self.fx.build(OLD_CREDIT_SOURCE)
        self.assertEqual(len(old), 17)
        self.assertAlmostEqual(old[0]["score"] - baseline, -0.125)
        rejection = self.expect_numeric_rejection()
        self.assertEqual(before, self.fx.raw_hashes())
        OBSERVATIONS.append(
            {
                "case": "RESULTS_cost_macro_plus_0.125",
                "old": "accepted",
                "old_score_change": old[0]["score"] - baseline,
                "new": "rejected",
                "rejection": rejection,
                "raw_hashes_unchanged": True,
            }
        )

    def test_02_pair_logratio_tamper_raw_hashes_unchanged(self):
        before = self.fx.raw_hashes()
        rows = self.fx.files[str(D / "COST_PAIRS155_ALL.json")]
        row = next(
            row
            for row in rows
            if row["resource"] == "fixed_logical" and row["comparison"] == "M/F"
        )
        row["log2_cpu_ratio"] += 0.125
        old = self.fx.build(OLD_CREDIT_SOURCE)
        self.assertEqual(len(old), 17)
        rejection = self.expect_numeric_rejection()
        self.assertEqual(before, self.fx.raw_hashes())
        OBSERVATIONS.append(
            {
                "case": "cost_pair_log2_ratio_plus_0.125",
                "old": "accepted",
                "new": "rejected",
                "rejection": rejection,
                "raw_hashes_unchanged": True,
            }
        )

    def test_03_repeated_learning_pair_does_not_replace_missing_seed(self):
        before = self.fx.raw_hashes()
        rows = self.fx.files[str(D / "LEARNING_PAIRS155_ALL.json")]
        selected = [i for i, row in enumerate(rows) if row["comparison"] == "M/F"]
        rows[selected[1]] = copy.deepcopy(rows[selected[0]])
        old = self.fx.build(OLD_CREDIT_SOURCE)
        self.assertEqual(len(old), 17)
        old_components = sum(len(p["raw_id_map"]) for p in old)
        self.assertEqual(old_components, 5288)
        with self.assertRaises(AssertionError):
            self.fx.build(CURRENT_SOURCE)
        self.assertEqual(before, self.fx.raw_hashes())
        OBSERVATIONS.append(
            {
                "case": "one_learning_seed_replaced_by_duplicate",
                "old": "accepted",
                "old_components": old_components,
                "new": "rejected",
                "raw_hashes_unchanged": True,
            }
        )


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        CreditReconciliationRegression
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    unchanged = (BUILD / "credit155.py").read_bytes() == CURRENT_SOURCE
    report = {
        "schema": "origin155_independent_credit_regression/v1",
        "scope": "local synthetic in-memory receipt arithmetic only; no fits, games, archives, or credit application",
        "old_credit_sha256": OLD_SHA,
        "new_credit_sha256": digest(CURRENT_SOURCE),
        "analyzer_source_sha256": digest(ANALYZER_SOURCE),
        "reconciler_source_sha256": digest(RECONCILER_SOURCE),
        "research_source_sha256": digest(RESEARCH_SOURCE),
        "test_source_sha256": digest(Path(__file__).read_bytes()),
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "credit_source_unchanged_during_run": unchanged,
        "observations": OBSERVATIONS,
    }
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    sys.exit(0 if result.wasSuccessful() and unchanged else 1)
