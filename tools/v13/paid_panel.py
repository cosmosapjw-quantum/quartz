"""Build an eight-empty endgame panel with the rules at the study anchor."""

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
    oracle = ROOT / "tools/v13/paid_panel.rs"
    (out / "deep_end.rs").write_bytes(oracle.read_bytes())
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
