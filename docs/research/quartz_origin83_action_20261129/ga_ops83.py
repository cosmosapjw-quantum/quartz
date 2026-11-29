from __future__ import annotations
import random
from typing import Dict, List, Sequence

def _lexicase(pop: List, scores: Dict[int, List[float]], rng: random.Random):
    cases = list(range(len(next(iter(scores.values())))))
    rng.shuffle(cases)
    cand = list(range(len(pop)))
    for c in cases:
        best = max(scores[i][c] for i in cand)
        cand = [i for i in cand if scores[i][c] >= best - 1e-12]
        if len(cand) == 1:
            break
    return pop[rng.choice(cand)]

def _mutate(g: List[str], rng: random.Random, genes: Sequence[str], max_len: int) -> List[str]:
    g = list(g)
    op = rng.choice(["insert", "delete", "replace", "swap"])
    if op == "insert" and len(g) < max_len:
        g.insert(rng.randrange(len(g) + 1), rng.choice(genes))
    elif op == "delete" and len(g) > 1:
        g.pop(rng.randrange(len(g)))
    elif op == "replace":
        g[rng.randrange(len(g))] = rng.choice(genes)
    elif op == "swap" and len(g) > 1:
        i, j = rng.sample(range(len(g)), 2)
        g[i], g[j] = g[j], g[i]
    return list(dict.fromkeys(g)) or [rng.choice(genes)]

def _cross(a: List[str], b: List[str], rng: random.Random, max_len: int) -> List[str]:
    i, j = rng.randint(0, len(a)), rng.randint(0, len(b))
    return list(dict.fromkeys(a[:i] + b[j:]))[:max_len] or a
