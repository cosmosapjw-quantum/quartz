from common169 import *
from concurrent.futures import ThreadPoolExecutor
import gzip, subprocess


def generate(task):
    i, l = task
    p = RUN / f"challenge_{l}.jsonl.gz"
    t = subprocess.check_output(
        [
            RUN / "baseline",
            "--coevol166",
            "counterfactual",
            l,
            "128",
            str(16970000 + i * 101),
        ],
        timeout=240,
    )
    assert len(t.splitlines()) == 128
    p.write_bytes(gzip.compress(t, mtime=0))


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(generate, enumerate(FAMILY)))
