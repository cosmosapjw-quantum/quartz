"""Controlled alternate histories from actual native export receipts, not arena outcomes."""

from experiment132 import *
import itertools


def perms(h, a, b):
    cur = len(h) % 2
    xs = [m for m in range(49) if a >> m & 1 and m not in h[::2]]
    ys = [m for m in range(49) if b >> m & 1 and m not in h[1::2]]
    if not 3 <= len(xs) + len(ys) <= 7:
        return
    # bounded to 3 or 5 additional moves; actual monotone same-side query after even suffix.
    if len(xs) + len(ys) not in (3, 5):
        return
    for x in itertools.permutations(xs):
        for y in itertools.permutations(ys):
            it = [iter(x), iter(y)]
            suffix = []
            try:
                for j in range(len(xs) + len(ys)):
                    suffix.append(next(it[(cur + j) % 2]))
            except StopIteration:
                continue
            k = h + suffix
            if any(terminal(k[:i]) is not None for i in range(len(h) + 1, len(k) + 1)):
                continue
            yield k


def candidates():
    out = []
    seen = set()
    for split in ("train", "calibration"):
        for line in (RUN / f"shadow_{split}.jsonl").open():
            g = json.loads(line)
            h = g["start"].copy()
            prior = [[], []]
            for z in g["moves"]:
                prior[len(h) % 2].append(h.copy())
                r = z["meta"]["resident128"]
                for c in r.get("proof131", {}).get("exports", []):
                    sk = tuple(c["key"])
                    for a, b, k in sorted(orbit(sk)):
                        if (a & key(h)[0]) != key(h)[0] or (b & key(h)[1]) != key(h)[1]:
                            continue
                        for target in perms(h, a, b):
                            tk = key(target)
                            if (
                                tk == sk
                                or canon(tk) != canon(sk)
                                or tag(target) is not None
                                or tag(target[:-1]) is not None
                            ):
                                continue
                            t = (tuple(h), tuple(target), sk)
                            if t in seen:
                                continue
                            seen.add(t)
                            out.append(
                                dict(
                                    source=c,
                                    roots=list(prior[len(h) % 2]),
                                    target=target,
                                    family=g["family"],
                                    rotated=rulekey(tk) != rulekey(sk),
                                )
                            )
                h.append(z["best"])
    return sorted(out, key=lambda x: (not x["rotated"], len(x["target"]), x["family"]))


def run():
    import torch

    torch.set_num_threads(1)
    cs = candidates()
    out = []
    hits = C.Counter()
    for c in cs[:16]:
        s = Side("S")
        try:
            rr = []
            for h in c["roots"]:
                z, ct = s.step(h, 32)
                rr.append(z)
            z, ct = s.step(c["target"][:-1], 32)
            im = [
                v
                for v in z["meta"]["resident128"].get("proof131", {}).get("imports", [])
                if tuple(v["key"]) == key(c["target"])
            ]
            hits["tried"] += 1
            if im:
                hits["imported"] += 1
                hits["rotated"] += c["rotated"]
                hits["different_strict_key"] += tuple(im[0]["source"]["key"]) != tuple(
                    im[0]["key"]
                )
            out.append(dict(candidate=c, replayed=rr, result=z, imports=im))
            print(
                "transport",
                hits["tried"],
                "rotated candidate",
                c["rotated"],
                "hits",
                len(im),
                flush=True,
            )
        finally:
            s.close()
    write(RUN / "TRANSPORT132.json", out)
    write(
        D / "TRANSPORT_SUMMARY132.json",
        dict(
            candidates=len(cs),
            rotated_candidates=sum(c["rotated"] for c in cs),
            counts=hits,
            scope="constructed alternative legal histories from shadow receipts, not population or playing-strength comparison",
        ),
    )
    print(json.dumps(dict(candidates=len(cs), hits=hits)), flush=True)


if __name__ == "__main__":
    run()
