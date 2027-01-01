"""Plot measured Origin151 finite-panel bounds; never label them confidence intervals."""

import argparse, json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(data, outdir):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5.8), gridspec_kw={"width_ratios": [1, 1.1]}
    )
    specs = [
        ("LC151vsB", "LC151 / B", "#426a8b"),
        ("LC151vsS5R", "LC151 / S5R", "#23836e"),
        ("S5RvsB", "S5R / B", "#ab5252"),
    ]
    for y, (key, label, color) in enumerate(specs[::-1]):
        r = data["native_full"][key]
        lo, hi = r["finite_panel_score_bounds"]
        axes[0].plot(
            [lo, hi], [y, y], lw=10, color=color, alpha=0.75, solid_capstyle="butt"
        )
        axes[0].scatter([lo, hi], [y, y], s=35, color=color, zorder=3)
        axes[0].text(
            (lo + hi) / 2,
            y + 0.17,
            f"{r['W']}W / {r['D']}D / {r['L']}L / {r['unresolved']}U",
            ha="center",
            fontsize=9,
        )
    axes[0].set_yticks(range(3), [x[1] for x in specs[::-1]])
    axes[0].set_ylim(-0.6, 2.65)
    axes[0].set_title("A  Native learning contrasts", loc="left", fontweight="bold")
    rows = [x for x in data["native_family_cards"] if x["contrast"] == "LC151vsB"]
    order = ["TTT", "Gomoku", "Chess", "Go", "Connect4", "Hex"]
    for y, name in enumerate(order[::-1]):
        r = next(x for x in rows if x["family"] == name)
        lo, hi = r["finite_panel_score_bounds"]
        axes[1].plot(
            [lo, hi], [y, y], lw=8, color="#426a8b", alpha=0.65, solid_capstyle="butt"
        )
        if lo == hi:
            axes[1].scatter([lo], [y], s=65, color="#426a8b", zorder=3)
        else:
            axes[1].scatter([lo, hi], [y, y], s=25, color="#426a8b", zorder=3)
        axes[1].text(
            0.99,
            y + 0.15,
            f"n={r['planned_nonalias']}, U={r['unresolved']}",
            ha="right",
            fontsize=8,
            color="#444444",
        )
    axes[1].set_yticks(range(6), order[::-1])
    axes[1].set_ylim(-0.65, 5.65)
    axes[1].set_title("B  LC151 / B by game family", loc="left", fontweight="bold")
    for ax in axes:
        ax.axvline(0.5, color="#262626", lw=1, ls="--", zorder=0)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Fixed-panel score: unresolved as all losses / all wins")
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)
    fig.suptitle(
        "QUARTZ Origin151: rescue versus S5R; superiority to B unresolved",
        x=0.04,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.065,
        "Descriptive censor bounds, NOT confidence intervals. Go19 model aliases excluded.\nTwo shared opening seeds per native setting; optimizer/color repeats are not independent samples.",
        fontsize=9,
        color="#444444",
    )
    fig.subplots_adjust(left=0.12, right=0.975, top=0.84, bottom=0.22, wspace=0.35)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        outdir / "OUTCOME_BOUNDS151.png",
        dpi=180,
        metadata={
            "Description": "Measured Origin151 fixed-panel censor bounds; not confidence intervals."
        },
    )
    fig.savefig(
        outdir / "OUTCOME_BOUNDS151.svg",
        metadata={
            "Description": "Measured Origin151 fixed-panel censor bounds; not confidence intervals.",
            "Date": None,
        },
    )
    svg = outdir / "OUTCOME_BOUNDS151.svg"
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    )
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input", type=Path, default=Path(__file__).with_name("SCORECARD151.json")
    )
    p.add_argument("--outdir", type=Path, default=Path(__file__).parent)
    a = p.parse_args()
    plot(json.loads(a.input.read_text()), a.outdir)
