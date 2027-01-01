"""Render the actual finite Origin158 panels; no inferential error bars."""

from pathlib import Path
import argparse
import hashlib
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = (
    HERE
    if (HERE / "C09_PRELIMINARY_READBACK158.json").exists()
    else HERE.parent / "theory"
)
parser = argparse.ArgumentParser()
parser.add_argument(
    "--head-readback",
    type=Path,
    default=DEFAULT_INPUT / "C09_PRELIMINARY_READBACK158.json",
)
parser.add_argument(
    "--root-readback",
    type=Path,
    default=DEFAULT_INPUT / "C09_ROOT_GAME_READBACK158.json",
)
parser.add_argument("--output", type=Path, default=Path.cwd() / "outputs")
args = parser.parse_args()
OUT = args.output.resolve()
OUT.mkdir(exist_ok=True, parents=True)
HEAD = args.head_readback.resolve()
ROOTS = args.root_readback.resolve()
h = json.loads(HEAD.read_text())
r = json.loads(ROOTS.read_text())
head = {
    x["mode"]: x
    for x in h["artifact_summaries"]
    if x.get("candidate") == "cv_adaptive1"
}
fit = next(x for x in h["independently_recomputed"] if x.get("contrast") == "J/F")
deploy = next(x["summaries"] for x in r["records"] if "summaries" in x)
deploy = {x["mode"]: x["all_pairs"] for x in deploy}
families = ["chess", "connect4", "go", "gomoku", "hex", "tictactoe"]
names = ["Chess", "Connect4", "Go", "Gomoku", "Hex", "Tic-tac-toe"]
data = dict(
    schema="origin158_figure_data/v1",
    aggregation="seeds within lane, lanes within family; no confidence intervals",
    higher_is_better=True,
    families=families,
    head_fixed_cpu_saving={
        k: head["fixed"]["families"]["cpu_saving"][k] for k in families
    },
    head_ce_gain={m: head[m]["families"]["test_ce_gain"] for m in ["fixed", "cpu"]},
    fullnetwork_relative_test_loss_gain=fit["families"],
    deployed_head_reference_regret_gain={
        m: deploy[m]["families"] for m in ["fixed", "cpu"]
    },
    reader_files=[
        dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        for p in [HEAD, ROOTS]
    ],
    authoritative_sources=[x for x in h["artifact_summaries"] if "artifact" in x]
    + [x for x in r["records"] if "artifact" in x],
)
(OUT / "Quartz_Origin158_Figure_Data.json").write_text(
    json.dumps(data, ensure_ascii=False, indent=2) + "\n"
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.facecolor": "white",
    }
)
fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.4), layout="constrained")
y = np.arange(len(families))
blue = "#2864ad"
orange = "#d2762b"
red = "#b13d3d"
green = "#25795c"


def setup(ax, title, xlabel):
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.axvline(0, color="#4d4d4d", linewidth=0.8)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontweight="bold", pad=13)
    ax.set_xlabel(xlabel, labelpad=9)


ax = axes[0, 0]
vals = np.array([data["head_fixed_cpu_saving"][k] * 100 for k in families])
ax.barh(y, vals, color=[green if v >= 0 else red for v in vals], height=0.56)
setup(ax, "A  Adaptive CV: fixed 96 updates", "CPU saving versus uniform4 (%)")
for i, v in enumerate(vals):
    ax.text(v - 1.3, i, f"{v:+.2f}", ha="right", va="center", fontsize=9)
ax.set_xlim(min(vals) - 15, 8)

ax = axes[0, 1]
for j, m in enumerate(["fixed", "cpu"]):
    ax.barh(
        y + (j - 0.5) * 0.3,
        [data["head_ce_gain"][m][k] for k in families],
        height=0.27,
        label="Fixed 96" if m == "fixed" else "Same requested CPU limit",
        color=blue if m == "fixed" else orange,
    )
setup(
    ax, "B  Adaptive CV: heldout head loss", "CE gain = uniform4 minus CV (nats/root)"
)
ax.legend(loc="lower left", fontsize=8, frameon=False)

ax = axes[1, 0]
vals = np.array(
    [data["fullnetwork_relative_test_loss_gain"][k] * 100 for k in families]
)
ax.barh(y, vals, color=[green if v >= 0 else red for v in vals], height=0.56)
setup(ax, "C  Full-network training: J versus F", "Relative heldout loss reduction (%)")
for i, v in enumerate(vals):
    ax.text(
        v + (0.018 if v >= 0 else -0.018),
        i,
        f"{v:+.4f}",
        ha="left" if v >= 0 else "right",
        va="center",
        fontsize=9,
    )
ax.set_xlim(min(vals) - 0.15, max(vals) + 0.17)

ax = axes[1, 1]
for j, m in enumerate(["fixed", "cpu"]):
    ax.barh(
        y + (j - 0.5) * 0.3,
        [data["deployed_head_reference_regret_gain"][m][k] for k in families],
        height=0.27,
        label="Fixed-trained head" if m == "fixed" else "CPU-limited-trained head",
        color=blue if m == "fixed" else orange,
    )
setup(
    ax,
    "D  Actual native use of trained heads",
    "Named-512-reference proxy regret reduction",
)
ax.legend(loc="upper left", fontsize=8, frameon=False)
fig.suptitle(
    "Quartz Origin158 — actual finite panels\nHigher is better in every panel; the proxy is not terminal playing strength",
    fontsize=15,
    fontweight="bold",
)
fig.savefig(OUT / "Quartz_Origin158_results.png", dpi=220)
fig.savefig(OUT / "Quartz_Origin158_results.pdf")
print(
    json.dumps(
        {
            "png": str(OUT / "Quartz_Origin158_results.png"),
            "pdf": str(OUT / "Quartz_Origin158_results.pdf"),
            "fixed_cpu_macro": head["fixed"]["cpu_saving"],
            "J_F_macro": fit["macro_fraction"],
            "deploy_macro": {m: deploy[m]["value"] for m in deploy},
        }
    )
)
