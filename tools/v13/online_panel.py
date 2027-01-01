"""Unknown horizon, independent held-out positions, same builder with only the seeds replaced."""

from pathlib import Path
import subprocess
import json
import sys
from . import dev_replay as d

ROOT = Path(__file__).resolve().parents[2]
BASE = "00237de0c3e155c554a5d9cdf7e913f4d1563ae3"


def main(out):
    out.mkdir(exist_ok=False)
    src = {}
    for f in [
        "game",
        "games/othello",
        "games/gomoku",
        "mcts/hetero139_hex",
        "mcts/hetero139_gravity",
    ]:
        path = out / (f.split("/")[-1].removeprefix("hetero139_") + ".rs")
        path.write_bytes(
            subprocess.check_output(
                ["git", "show", BASE + ":src/" + f + ".rs"], cwd=ROOT
            )
        )
        src[f] = d.digest(path)
    original = ROOT / "tools/v13/paid_panel.rs"
    builder = ROOT / "tools/v13/paid_panel.py"
    d.require(
        d.digest(original)
        == "d9029cdea2ee6233e429e7ebc1811ec6a2d0a2c753b36e636bc0c35356a127f7"
        and d.digest(builder)
        == "8fe9d21d537da14fb9ff32d361aefe5cac8ade7f9a21270f17e76951c57e2c7f",
        "builder drift",
    )
    raw = original.read_bytes()
    for i in range(5):
        seed = str(510010 + i).encode()
        d.require(raw.count(seed) == 1, "seed multiplicity")
        raw = raw.replace(seed, str(550010 + i).encode())
    oracle = out / "deep_end.rs"
    oracle.write_bytes(raw)
    libs = d.OUT / "build/release/build"
    (rng,) = libs.glob("rand/*/out/librand-*.rlib")
    paths = ["-Ldependency=" + str(x) for x in sorted(libs.glob("*/*/out"))]
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "-O",
            "deep_end.rs",
            "--extern",
            "rand=" + str(rng),
            *paths,
        ],
        cwd=out,
        check=True,
    )
    with (out / "panel.jsonl").open("x") as f:
        subprocess.run([str(out / "deep_end")], stdout=f, check=True)
    (out / "origin.json").write_text(
        json.dumps(
            dict(
                base=BASE,
                rules=src,
                rand=d.digest(rng),
                oracle=d.digest(oracle),
                builder=d.digest(Path(__file__)),
                panel=d.digest(out / "panel.jsonl"),
                binary=d.digest(out / "deep_end"),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
