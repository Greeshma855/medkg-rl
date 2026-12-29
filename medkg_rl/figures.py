"""Figures for the paper, written to paper/figures/."""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .agents import AGENTS  # noqa: E402
from .analyze import load, main_runs  # noqa: E402

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
    }
)

COLORS = {
    "random": "#9aa0ab",
    "guideline": "#6b7280",
    "dqn_nokg": "#f59e0b",
    "dqn_hard_all": "#dc2626",
    "dqn_soft_all": "#2563eb",
    "medkg_rl_no_prior": "#7c3aed",
    "medkg_rl_no_shield": "#0891b2",
    "medkg_rl": "#15803d",
}
LABEL = {k: v.name for k, v in AGENTS.items()}
# same names as the tables
LABEL.update(dqn_hard_all="DQN, all-hard KG", dqn_soft_all="DQN, all-soft KG", medkg_rl="MedKG-RL")


def smooth(xs: list[float], w: int = 50) -> list[float]:
    out = []
    for i in range(len(xs)):
        lo = max(0, i - w)
        out.append(statistics.mean(xs[lo : i + 1]))
    return out


def fig_learning_curves(runs: list[dict], out: pathlib.Path) -> None:
    by_agent: dict[str, list[list[float]]] = defaultdict(list)
    for r in runs:
        if r.get("curve"):
            by_agent[r["agent"]].append(r["curve"])
    if not by_agent:
        return
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    for key in ("dqn_nokg", "dqn_hard_all", "dqn_soft_all", "medkg_rl"):
        curves = by_agent.get(key)
        if not curves:
            continue
        n = min(len(c) for c in curves)
        mean = [statistics.mean(c[i] for c in curves) for i in range(n)]
        sd = [statistics.stdev([c[i] for c in curves]) if len(curves) > 1 else 0 for i in range(n)]
        m, s = smooth(mean), smooth(sd)
        x = range(n)
        ax.plot(x, m, color=COLORS[key], lw=1.4, label=LABEL[key])
        ax.fill_between(
            x, [a - b for a, b in zip(m, s)], [a + b for a, b in zip(m, s)],
            color=COLORS[key], alpha=0.12, lw=0,
        )
    ax.set_xlabel("training episode")
    ax.set_ylabel("episode return (true objective)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.savefig(out / "learning_curves.png")
    plt.close(fig)


def fig_main_bars(summary: dict, out: pathlib.Path) -> None:
    main = summary["main"]
    keys = [k for k in COLORS if k in main]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
    panels = [
        ("control_rate", "Patients fully controlled", False),
        ("adverse_events", "Adverse events per patient", True),
        ("unsafe_actions", "Unsafe prescriptions per patient", True),
    ]
    for ax, (metric, title, lower_better) in zip(axes, panels):
        vals = [main[k][metric]["mean"] for k in keys]
        errs = [main[k][metric]["sd"] for k in keys]
        ax.barh(
            range(len(keys)), vals, xerr=errs, color=[COLORS[k] for k in keys],
            height=0.65, error_kw={"lw": 0.8, "capsize": 2},
        )
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels([LABEL[k] for k in keys], fontsize=6.6)
        ax.invert_yaxis()
        ax.set_title(title + ("  (lower is better)" if lower_better else ""), fontsize=7.6)
        ax.grid(axis="y", visible=False)
    fig.savefig(out / "main_results.png")
    plt.close(fig)


def fig_robustness(rob: list[dict], out: pathlib.Path) -> None:
    if not rob:
        return
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for r in rob:
        if r["mode"] == "clean":  # the shared undamaged point of every panel
            for m in ("delete", "corrupt", "bias"):
                grouped[(m, 0.0, r["agent"])].append(r["metrics"])
        else:
            grouped[(r["mode"], r["fraction"], r["agent"])].append(r["metrics"])
    order = ["delete", "corrupt", "bias"]
    modes = [m for m in order if any(k[0] == m for k in grouped)]
    agents = [a for a in COLORS if a != "dqn_nokg" and any(k[2] == a for k in grouped)]

    fig, axes = plt.subplots(2, len(modes), figsize=(7.2, 4.4), sharey="row")
    titles = {
        "delete": "(a) edges missing at random",
        "corrupt": "(b) edges rewired at random",
        "bias": "(c) the best therapies missing",
    }
    for col, mode in enumerate(modes):
        for row, (metric, ylabel) in enumerate(
            [("control_rate", "patients controlled"), ("unsafe_actions", "unsafe prescriptions")]
        ):
            ax = axes[row][col] if len(modes) > 1 else axes[row]
            fracs = sorted({k[1] for k in grouped if k[0] == mode})
            for key in agents:
                ys, es = [], []
                for f in fracs:
                    rows = grouped.get((mode, f, key), [])
                    if not rows:
                        ys.append(None); es.append(0); continue
                    vals = [r[metric] for r in rows]
                    ys.append(statistics.mean(vals))
                    es.append(statistics.stdev(vals) if len(vals) > 1 else 0)
                xs = [f for f, y in zip(fracs, ys) if y is not None]
                yy = [y for y in ys if y is not None]
                ee = [e for e, y in zip(es, ys) if y is not None]
                if not yy:
                    continue
                ax.errorbar(
                    xs, yy, yerr=ee, color=COLORS[key], marker="o", ms=3.2, lw=1.4,
                    capsize=2, elinewidth=0.7, label=LABEL[key],
                )
            base = grouped.get((mode, 0.0, "dqn_nokg"))
            if base:  # uses no graph, so damage cannot reach it
                ax.axhline(statistics.mean([r[metric] for r in base]), color=COLORS["dqn_nokg"],
                           ls="--", lw=1.1, label=LABEL["dqn_nokg"])
            if row == 0:
                ax.set_title(titles.get(mode, mode), fontsize=8.5)
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=8)
            if row == 1:
                ax.set_xlabel("fraction of the agent's KG damaged", fontsize=8)
    handles, labels = (axes[0][0] if len(modes) > 1 else axes[0]).get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7, ncol=2, loc="upper center",
               bbox_to_anchor=(0.5, 1.06))
    fig.savefig(out / "robustness.png")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=pathlib.Path, default=pathlib.Path("results"))
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("paper/figures"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    runs = main_runs(a.results)
    rob = load(a.results, "robustness")
    summary = json.loads((a.results / "summary.json").read_text())

    fig_learning_curves(runs, a.out)
    fig_main_bars(summary, a.out)
    fig_robustness(rob, a.out)
    print("wrote figures to", a.out)


if __name__ == "__main__":
    main()
