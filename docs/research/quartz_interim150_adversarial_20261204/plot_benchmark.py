#!/usr/bin/env python3
"""Publication figure from existing aggregate values only; no new inference."""

from pathlib import Path
import hashlib, json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

D = Path(__file__).resolve().parent
source = D / "RESULTS.json"
blob = source.read_bytes()
source_sha = hashlib.sha256(blob).hexdigest()
r = json.loads(blob)
assert r["status"] == "COMPLETE_ACTUAL_EVIDENCE_WITH_EXPLICIT_LIMITATIONS"
locked = {
    x["model"]: x
    for x in r["locked"]["by_job"]
    if x["phase"] == "locked" and x["x"] == "C3LI_t1@64" and x["y"] == "A1_t1@64"
}
model_order = ["NN7_41", "NN7_101", "NN7_211", "NN7_X1"]
assert set(locked) == set(model_order)
fresh = {x["comparison"]: x for x in r["nn7"]["by_comparison"]}
fresh_order = [
    ("same_A1_trained_vs_A1", "Search: A1-trained\nvs A1"),
    ("same_A1_trained_vs_PUCT", "Search: A1-trained\nvs PUCT"),
    ("same_C3LI_trained_vs_A1", "Search: C3LI-trained\nvs A1"),
    ("same_C3LI_trained_vs_PUCT", "Search: C3LI-trained\nvs PUCT"),
    ("learning", "Learning only\nsame A1 search"),
    ("combined", "Combined\nsecondary comparison"),
]
assert set(fresh) == {k for k, _ in fresh_order}
transfer = {x["family"]: x for x in r["generic_stateful"]["by_family"]}
families = ["TTT", "Gomoku", "Chess", "Go"]
assert set(transfer) == set(families)
assert all(x["candidate_scope"] == "generic_meta23_subset" for x in transfer.values())

BLUE = "#2166AC"
ORANGE = "#D97706"
RED = "#B2182B"
PURPLE = "#7B3294"
GRAY = "#65758B"
INK = "#172338"
GRID = "#DCE3EC"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 10,
        "axes.edgecolor": "#AEB9C8",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.grid": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
        "svg.hashsalt": source_sha,
    }
)
fig = plt.figure(figsize=(18.5, 7.4))
outer = fig.add_gridspec(
    1,
    3,
    left=0.065,
    right=0.983,
    bottom=0.255,
    top=0.715,
    width_ratios=[1.15, 1.38, 1.17],
    wspace=0.61,
)
a_grid = outer[0].subgridspec(1, 2, width_ratios=[1, 1], wspace=0.10)
a_score = fig.add_subplot(a_grid[0])
a_cost = fig.add_subplot(a_grid[1], sharey=a_score)
b = fig.add_subplot(outer[1])
c = fig.add_subplot(outer[2])


def axis_style(ax):
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=3, color="#B3BCC8")


for ax in (a_score, a_cost, b, c):
    axis_style(ax)

# Panel A: separate horizontal axes avoid equating score and cost numerically.
for y, model in enumerate(model_order):
    row = locked[model]
    score = row["completed_score"]
    cost = row["candidate_to_reference_per_move_ratios"]["rows_per_move"]
    color = RED if model == "NN7_X1" else BLUE
    if model == "NN7_X1":
        for ax in (a_score, a_cost):
            ax.axhspan(y - 0.43, y + 0.43, color="#FCEDF0", zorder=0)
    a_score.barh(y, score, height=0.42, color=color, alpha=0.94, zorder=3)
    a_score.text(
        score + 0.035,
        y,
        f"{score:.2f}",
        va="center",
        ha="left",
        fontsize=9,
        fontweight="bold",
        color=color,
    )
    a_cost.plot(cost, y, "D", color=ORANGE, ms=7, zorder=4)
    a_cost.text(
        cost + 0.055, y, f"{cost:.2f}", va="center", ha="left", fontsize=9, color=ORANGE
    )
a_score.set_yticks(range(4), ["NN7_41", "NN7_101", "NN7_211", "NN7_X1"])
a_score.set_ylim(3.60, -0.60)
a_cost.tick_params(axis="y", left=False, labelleft=False)
for ax in (a_score, a_cost):
    ax.set_xlim(0, 1.20)
    ax.set_xticks([0, 0.5, 1])
a_score.axvline(0.5, color=GRAY, ls=(0, (4, 3)), lw=1, zorder=2)
a_cost.axvline(1, color=GRAY, ls=(0, (4, 3)), lw=1, zorder=2)
a_score.set_xlabel("Game score\n0.5 = even")
a_cost.set_xlabel("NN rows/move ratio\n1 = equal cost")
a_score.text(
    0.0, 1.035, "Score", transform=a_score.transAxes, fontweight="bold", fontsize=10
)
a_cost.text(
    0.0,
    1.035,
    "Physical NN cost",
    transform=a_cost.transAxes,
    fontweight="bold",
    fontsize=10,
)

# Panel B: existing descriptive scores, with teacher effect isolated.
for y, (key, label) in enumerate(fresh_order):
    row = fresh[key]
    score = row["completed_score"]
    color = RED if key == "learning" else (PURPLE if key == "combined" else BLUE)
    if key == "learning":
        b.axhspan(y - 0.43, y + 0.43, color="#FCEDF0", zorder=0)
    b.barh(y, score, height=0.57, color=color, alpha=0.94, zorder=3)
    b.text(
        score + 0.018,
        y,
        f"{row['win']}/{row['executed']}  ({score:.3f})",
        va="center",
        ha="left",
        fontsize=9,
        color=color,
        fontweight="bold",
    )
b.axhline(3.52, color="#B7C1CF", lw=0.8)
b.axvline(0.5, color=GRAY, ls=(0, (4, 3)), lw=1, zorder=2)
b.set_yticks(range(len(fresh_order)), [label for _, label in fresh_order])
b.tick_params(axis="y", labelsize=9)
b.set_ylim(5.65, -0.65)
b.set_xlim(0, 1.24)
b.set_xticks([0, 0.25, 0.5, 0.75, 1])
b.set_xlabel("Game score (0.5 = even)")
b.text(
    0,
    1.035,
    "Labels: wins / games  (score)",
    transform=b.transAxes,
    fontsize=9,
    color=GRAY,
)

# Panel C: already-aggregated candidate/reference ratios, including setup transport.
for y, fam in enumerate(families):
    values = transfer[fam]["candidate_to_reference_per_move_ratios"]
    nn = values["rows_per_move"]
    cpu = values["cpu_ms_per_move"]
    c.plot(nn, y - 0.13, "o", color=BLUE, ms=7, zorder=3)
    c.plot(cpu, y + 0.13, "s", color=PURPLE, ms=7, zorder=3)
    c.text(
        nn + 0.035,
        y - 0.13,
        f"{nn:.2f}",
        va="center",
        ha="left",
        fontsize=9,
        color=BLUE,
    )
    c.text(
        cpu + 0.035,
        y + 0.13,
        f"{cpu:.2f}",
        va="center",
        ha="left",
        fontsize=9,
        color=PURPLE,
    )
c.axvline(1, color=GRAY, ls=(0, (4, 3)), lw=1, zorder=2)
c.set_yticks(range(4), families)
c.set_ylim(3.60, -0.60)
c.set_xlim(0.28, 1.65)
c.set_xticks([0.5, 0.75, 1, 1.25, 1.5])
c.set_xlabel("Candidate / baseline cost per move\n1 = equal measured cost")
c.legend(
    handles=[
        Line2D([0], [0], marker="o", lw=0, color=BLUE, label="Physical NN rows", ms=7),
        Line2D([0], [0], marker="s", lw=0, color=PURPLE, label="Total CPU", ms=7),
    ],
    loc="upper center",
    bbox_to_anchor=(0.5, -0.195),
    frameon=False,
    ncol=2,
    fontsize=9,
    handletextpad=0.4,
    columnspacing=1.2,
)

panel_specs = [
    (
        outer[0],
        "A   Locked checkpoint dependence",
        "C3LI vs A1; serial, 64 requested iterations",
    ),
    (
        outer[1],
        "B   Fresh NN7: search and learning",
        "Search-only, learning-only, and combined conditions",
    ),
    (
        outer[2],
        "C   Stateful generic transfer",
        "Generic meta23 subset; family-level cost ratios",
    ),
]
for spec, title, subtitle in panel_specs:
    box = spec.get_position(fig)
    fig.text(
        box.x0, 0.822, title, ha="left", va="bottom", fontsize=12, fontweight="bold"
    )
    fig.text(box.x0, 0.779, subtitle, ha="left", va="bottom", fontsize=9, color=GRAY)

fig.text(
    0.065, 0.947, "QUARTZ interim benchmark", fontsize=20, fontweight="bold", ha="left"
)
fig.text(
    0.065,
    0.902,
    "Evaluator dependence, training controls, and the difference between fewer NN evaluations and lower CPU cost",
    fontsize=12,
    ha="left",
    color=GRAY,
)
notes = [
    "Repeated panels: A uses 8 opening blocks x 2 colors per checkpoint. B uses 8 opening blocks x 2 colors x 2 optimizer seeds per contrast.",
    "C uses 2 opening blocks per configuration, swapped colors, and reused openings at caps 16/32. Total costs include native-session setup and transport.",
    "Descriptive scores and measured cost ratios; no confidence intervals or pooled-superiority claim. Family aggregates are configuration mixtures.",
]
for y, text in zip((0.119, 0.083, 0.047), notes):
    fig.text(0.065, y, text, fontsize=9, color=GRAY, ha="left")
fig.text(
    0.983,
    0.015,
    "Source: RESULTS.json  " + source_sha[:12],
    ha="right",
    fontsize=8,
    color=GRAY,
)

png = D / "benchmark_summary.png"
svg = D / "benchmark_summary.svg"
fig.savefig(
    png,
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.16,
    metadata={
        "Title": "QUARTZ interim benchmark",
        "Description": "Existing RESULTS.json descriptive values only; SHA256 "
        + source_sha,
    },
)
fig.savefig(
    svg,
    bbox_inches="tight",
    pad_inches=0.16,
    metadata={
        "Title": "QUARTZ interim benchmark",
        "Description": "Existing RESULTS.json descriptive values only; SHA256 "
        + source_sha,
        "Date": None,
    },
)
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
plt.close(fig)
coverage = {x["family"]: len(x["configurations"]) for x in r["six_family_coverage"]}
print(
    json.dumps(
        dict(
            source_sha=source_sha,
            matplotlib=matplotlib.__version__,
            coverage=coverage,
            configuration_total=sum(coverage.values()),
            files=[
                dict(
                    path=str(p),
                    bytes=p.stat().st_size,
                    sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                )
                for p in (Path(__file__), png, svg)
            ],
        ),
        sort_keys=True,
    )
)
