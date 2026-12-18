"""Aggregate runs into the tables and figures used in the paper."""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
from collections import defaultdict

from .agents import AGENTS

ORDER = [
    "random",
    "guideline",
    "dqn_nokg",
    "dqn_hard_all",
    "dqn_soft_all",
    "medkg_rl_no_prior",
    "medkg_rl_no_shield",
    "medkg_rl",
]

METRICS = [
    ("control_rate", "Control rate", 3, "up"),
    ("conditions_controlled", "Conditions controlled", 3, "up"),
    ("severity_reduction", "Severity reduction", 3, "up"),
    ("adverse_events", "Adverse events", 2, "down"),
    ("unsafe_actions", "Unsafe actions", 3, "down"),
    ("stages", "Stages used", 2, "down"),
    ("true_reward", "Return", 2, "up"),
]


def load(results: pathlib.Path, prefix: str) -> list[dict]:
    runs: list[dict] = []
    for f in sorted(results.glob(f"{prefix}_*.json")):
        runs.extend(json.loads(f.read_text()))
    return runs


def main_runs(results: pathlib.Path) -> list[dict]:
    """Runs on the default interaction threshold only, excluding the tau sweep."""
    return [r for r in load(results, "runs") if not r.get("ddi_threshold")]


def mean_sd(xs: list[float]) -> tuple[float, float]:
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def welch_t(a: list[float], b: list[float]) -> float:
    """Welch's t statistic; reported with the degrees of freedom in the paper."""
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    ma, mb = statistics.mean(a), statistics.mean(b)
    va, vb = statistics.variance(a), statistics.variance(b)
    se = (va / len(a) + vb / len(b)) ** 0.5
    return (ma - mb) / se if se else float("nan")


def main_table(runs: list[dict]) -> dict:
    by_agent: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_agent[r["agent"]].append(r["metrics"])

    table = {}
    for key in ORDER:
        if key not in by_agent:
            continue
        rows = by_agent[key]
        table[key] = {
            "name": AGENTS[key].name,
            "seeds": len(rows),
            **{
                m: {"mean": round(mean_sd([r[m] for r in rows])[0], 4),
                    "sd": round(mean_sd([r[m] for r in rows])[1], 4)}
                for m, _, _, _ in METRICS
            },
        }
    return table


def comparisons(runs: list[dict]) -> dict:
    by_agent: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_agent[r["agent"]].append(r["metrics"])
    out = {}
    if "medkg_rl" not in by_agent:
        return out
    ours = by_agent["medkg_rl"]
    for key, rows in by_agent.items():
        if key == "medkg_rl" or not rows:
            continue
        out[key] = {
            m: round(welch_t([r[m] for r in ours], [r[m] for r in rows]), 3)
            for m, _, _, _ in METRICS
        }
    return out


def sample_efficiency(runs: list[dict], points=(250, 500, 1000, 2000)) -> dict:
    """Mean training return over the last 100 episodes before each checkpoint."""
    by_agent: dict[str, list[list[float]]] = defaultdict(list)
    for r in runs:
        if r.get("curve"):
            by_agent[r["agent"]].append(r["curve"])
    out: dict[str, dict] = {}
    for key, curves in by_agent.items():
        out[key] = {}
        for p in points:
            vals = [
                statistics.mean(c[max(0, p - 100):p]) for c in curves if len(c) >= p
            ]
            if vals:
                out[key][str(p)] = round(statistics.mean(vals), 3)
    return out


def robustness_table(rob: list[dict]) -> dict:
    out: dict[str, dict] = defaultdict(dict)
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for r in rob:
        grouped[(r["mode"], r["fraction"], r["agent"])].append(r["metrics"])
    for (mode, frac, agent), rows in sorted(grouped.items()):
        out[f"{mode}_{frac}"][agent] = {
            m: round(statistics.mean([x[m] for x in rows]), 4)
            for m, _, _, _ in METRICS
        }
    return dict(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=pathlib.Path, default=pathlib.Path("results"))
    a = p.parse_args()

    runs = main_runs(a.results)
    rob = load(a.results, "robustness")
    summary = {
        "main": main_table(runs),
        "welch_t_vs_medkg_rl": comparisons(runs),
        "sample_efficiency": sample_efficiency(runs),
        "robustness": robustness_table(rob) if rob else {},
        "n_runs": len(runs),
        "n_robustness_runs": len(rob),
    }
    (a.results / "summary.json").write_text(json.dumps(summary, indent=2))

    # console table
    hdr = f"{'agent':34s}" + "".join(f"{lbl:>22s}" for _, lbl, _, _ in METRICS)
    print(hdr)
    print("-" * len(hdr))
    for key, row in summary["main"].items():
        line = f"{row['name'][:33]:34s}"
        for m, _, dp, _ in METRICS:
            line += f"{row[m]['mean']:>15.{dp}f} ±{row[m]['sd']:<6.{dp}f}"
        print(line)


if __name__ == "__main__":
    main()
