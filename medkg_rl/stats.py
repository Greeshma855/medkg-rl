"""Significance tests for the comparisons the paper actually claims.

Welch's unequal-variance t-test on per-seed means, two-sided. Seeds are the
unit of analysis: each seed is an independently trained agent evaluated on the
same held-out cohort.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
from collections import defaultdict

from scipy import stats as sps

from .analyze import load


def welch(a: list[float], b: list[float]) -> dict:
    t, p = sps.ttest_ind(a, b, equal_var=False)
    na, nb = len(a), len(b)
    va, vb = statistics.variance(a), statistics.variance(b)
    df = (va / na + vb / nb) ** 2 / (
        (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
    )
    pooled = (((na - 1) * va + (nb - 1) * vb) / (na + nb - 2)) ** 0.5
    return {
        "mean_a": round(statistics.mean(a), 4),
        "mean_b": round(statistics.mean(b), 4),
        "diff": round(statistics.mean(a) - statistics.mean(b), 4),
        "t": round(float(t), 3),
        "df": round(float(df), 1),
        "p": float(f"{float(p):.2g}"),
        "cohen_d": round((statistics.mean(a) - statistics.mean(b)) / pooled, 2)
        if pooled
        else float("nan"),
        "n_a": na,
        "n_b": nb,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=pathlib.Path, default=pathlib.Path("results"))
    a = ap.parse_args()

    runs = load(a.results, "runs")
    rob = load(a.results, "robustness")

    main_by: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if r.get("ddi_threshold"):
            continue
        for k, v in r["metrics"].items():
            if isinstance(v, (int, float)):
                main_by[r["agent"]][k].append(v)

    rob_by: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rob:
        for k, v in r["metrics"].items():
            if isinstance(v, (int, float)):
                rob_by[(r["mode"], r["fraction"], r["agent"])][k].append(v)

    out: dict[str, dict] = {}

    def add(name: str, a_vals: list[float], b_vals: list[float]) -> None:
        if len(a_vals) > 1 and len(b_vals) > 1:
            out[name] = welch(a_vals, b_vals)

    m = main_by
    add("clean/control: medkg_rl vs dqn_nokg",
        m["medkg_rl"]["control_rate"], m["dqn_nokg"]["control_rate"])
    add("clean/control: medkg_rl vs guideline",
        m["medkg_rl"]["control_rate"], m["guideline"]["control_rate"])
    add("clean/control: dqn_hard_all vs medkg_rl",
        m["dqn_hard_all"]["control_rate"], m["medkg_rl"]["control_rate"])
    add("clean/unsafe: medkg_rl vs dqn_nokg",
        m["medkg_rl"]["unsafe_actions"], m["dqn_nokg"]["unsafe_actions"])
    add("ablation/control: medkg_rl vs no_prior",
        m["medkg_rl"]["control_rate"], m["medkg_rl_no_prior"]["control_rate"])
    add("ablation/unsafe: medkg_rl vs no_shield",
        m["medkg_rl"]["unsafe_actions"], m["medkg_rl_no_shield"]["unsafe_actions"])

    for frac in (0.3, 0.6, 0.8):
        key = ("bias", frac)
        add(f"bias{int(frac * 100)}/control: medkg_rl vs dqn_hard_all",
            rob_by[(*key, "medkg_rl")]["control_rate"],
            rob_by[(*key, "dqn_hard_all")]["control_rate"])
        add(f"bias{int(frac * 100)}/control: medkg_rl vs dqn_soft_all",
            rob_by[(*key, "medkg_rl")]["control_rate"],
            rob_by[(*key, "dqn_soft_all")]["control_rate"])
        add(f"bias{int(frac * 100)}/unsafe: medkg_rl vs dqn_soft_all",
            rob_by[(*key, "medkg_rl")]["unsafe_actions"],
            rob_by[(*key, "dqn_soft_all")]["unsafe_actions"])
    nokg = rob_by[("clean", 0.0, "dqn_nokg")]["control_rate"]
    add("bias80/control: medkg_rl vs dqn_nokg", rob_by[("bias", 0.8, "medkg_rl")]["control_rate"], nokg)
    for mode in ("delete", "corrupt"):
        for ag in ("dqn_hard_all", "medkg_rl"):
            add(f"{mode}50/control: {ag} vs its clean run",
                rob_by[(mode, 0.5, ag)]["control_rate"], rob_by[("clean", 0.0, ag)]["control_rate"])

    (a.results / "significance.json").write_text(json.dumps(out, indent=2))
    for k, v in out.items():
        print(
            f"{k:52s} {v['mean_a']:.3f} vs {v['mean_b']:.3f}  "
            f"t({v['df']})={v['t']}  p={v['p']}  d={v['cohen_d']}"
        )


if __name__ == "__main__":
    main()
