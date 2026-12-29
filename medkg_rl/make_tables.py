"""Generate the paper's LaTeX tables from results/summary.json."""

from __future__ import annotations

import argparse
import json
import pathlib

from .analyze import ORDER

ROWS = [
    ("control_rate", "Control rate", 3, True),
    ("conditions_controlled", "Conditions controlled", 3, True),
    ("adverse_events", "Adverse events", 2, False),
    ("unsafe_actions", "Unsafe prescriptions", 3, False),
    ("true_reward", "Return", 2, True),
]

SHORT = {
    "random": "Random",
    "guideline": "Guideline rule",
    "dqn_nokg": "DQN, no KG",
    "dqn_hard_all": "DQN, all-hard KG",
    "dqn_soft_all": "DQN, all-soft KG",
    "medkg_rl_no_prior": "\\quad w/o soft prior",
    "medkg_rl_no_shield": "\\quad w/o safety shield",
    "medkg_rl": "\\textbf{MedKG-RL}",
}


def main_table(summary: dict) -> str:
    main = summary["main"]
    keys = [k for k in ORDER if k in main]
    best = {}
    for metric, _, _, higher in ROWS:
        vals = {k: main[k][metric]["mean"] for k in keys}
        best[metric] = (max if higher else min)(vals, key=vals.get)

    head = " & ".join(["Agent"] + [lbl for _, lbl, _, _ in ROWS])
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Held-out performance on 300 simulated multi-morbid patients, "
        "mean $\\pm$ s.d. over 5 seeds. Arrows give the preferred direction. "
        "Best value in each column is bold.}",
        "\\label{tab:main}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{l" + "r" * len(ROWS) + "}",
        "\\toprule",
        head.replace("Control rate", "Control $\\uparrow$")
        .replace("Conditions controlled", "Cond.\\ contr.\\ $\\uparrow$")
        .replace("Severity reduction", "Severity red.\\ $\\uparrow$")
        .replace("Adverse events", "Adverse ev.\\ $\\downarrow$")
        .replace("Unsafe prescriptions", "Unsafe presc.\\ $\\downarrow$")
        .replace("Stages used", "Stages $\\downarrow$")
        .replace("Return", "Return $\\uparrow$")
        + " \\\\",
        "\\midrule",
    ]
    for k in keys:
        if k == "medkg_rl_no_prior":
            lines.append("\\midrule\n\\multicolumn{6}{l}{\\emph{Ablations of MedKG-RL}} \\\\")
        cells = [SHORT.get(k, k)]
        for metric, _, dp, _ in ROWS:
            m = main[k][metric]["mean"]
            s = main[k][metric]["sd"]
            cell = f"{m:.{dp}f}\\,$\\pm$\\,{s:.{dp}f}"
            if best[metric] == k:
                cell = "\\textbf{" + cell + "}"
            cells.append(cell)
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def robustness_table(summary: dict) -> str:
    rob = summary.get("robustness", {})
    if not rob:
        return "% robustness results not available\n"
    agents = ["dqn_hard_all", "dqn_soft_all", "medkg_rl"]
    modes = [
        ("clean", "None"),
        ("delete", "Random deletion"),
        ("corrupt", "Random rewiring"),
        ("bias", "Best drugs missing"),
    ]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Control rate (higher is better) and unsafe prescriptions per "
        "patient (lower is better) as the agent's knowledge graph is damaged while "
        "the simulated world keeps the truth. Mean over 5 seeds; every agent is trained for 1,200 "
        "episodes and tested on 200 patients.}",
        "\\label{tab:robust}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        " & & \\multicolumn{2}{c}{DQN, all-hard KG} & \\multicolumn{2}{c}{DQN, all-soft KG}"
        " & \\multicolumn{2}{c}{\\textbf{MedKG-RL}} \\\\",
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
        "Damage & Level & Control & Unsafe & Control & Unsafe & Control & Unsafe \\\\",
        "\\midrule",
    ]
    for mi, (mode, label) in enumerate(modes):
        fracs = sorted(
            {float(k.split("_")[1]) for k in rob if k.rsplit("_", 1)[0] == mode}
        )
        for i, f in enumerate(fracs):
            cells = [label if i == 0 else "", f"{int(f * 100)}\\%"]
            for a in agents:
                m = rob.get(f"{mode}_{f}", {}).get(a, {})
                cells.append("--" if not m else f"{m['control_rate']:.3f}")
                cells.append("--" if not m else f"{m['unsafe_actions']:.3f}")
            lines.append(" & ".join(cells) + " \\\\")
        if mi < len(modes) - 1:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


LABELS = {
    "clean/control: medkg_rl vs dqn_nokg": ("Control rate", "MedKG-RL vs DQN without the KG"),
    "clean/control: medkg_rl vs guideline": ("Control rate", "MedKG-RL vs the guideline rule"),
    "clean/control: dqn_hard_all vs medkg_rl": ("Control rate", "All-hard KG vs MedKG-RL"),
    "clean/unsafe: medkg_rl vs dqn_nokg": ("Unsafe presc.", "MedKG-RL vs DQN without the KG"),
    "ablation/control: medkg_rl vs no_prior": ("Control rate", "MedKG-RL vs itself without the soft prior"),
    "ablation/unsafe: medkg_rl vs no_shield": ("Unsafe presc.", "MedKG-RL vs itself without the shield"),
    "bias30/control: medkg_rl vs dqn_hard_all": ("Control rate", "MedKG-RL vs all-hard KG, 30\\% lag"),
    "bias60/control: medkg_rl vs dqn_hard_all": ("Control rate", "MedKG-RL vs all-hard KG, 60\\% lag"),
    "bias80/control: medkg_rl vs dqn_hard_all": ("Control rate", "MedKG-RL vs all-hard KG, 80\\% lag"),
    "bias80/control: medkg_rl vs dqn_nokg": ("Control rate", "MedKG-RL vs DQN without the KG, 80\\% lag"),
    "bias80/control: medkg_rl vs dqn_soft_all": ("Control rate", "MedKG-RL vs all-soft KG, 80\\% lag"),
    "bias80/unsafe: medkg_rl vs dqn_soft_all": ("Unsafe presc.", "MedKG-RL vs all-soft KG, 80\\% lag"),
}


def significance_table(sig: dict) -> str:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Welch's unequal-variance $t$-test on per-seed means, two-sided. "
        "Each seed is an independently trained agent scored on the same held-out cohort. Lag is the share of the most effective therapies missing from the graph.}",
        "\\label{tab:sig}",
        "\\footnotesize",
        "\\begin{tabular}{llrrr}",
        "\\toprule",
        "Measure & Comparison & $\\Delta$ & $t$ & $p$ \\\\",
        "\\midrule",
    ]
    for key, (measure, label) in LABELS.items():
        v = sig.get(key)
        if not v:
            continue
        p_val = v["p"]
        p_txt = "$<$0.001" if p_val < 0.001 else f"{p_val:.3f}".rstrip("0").rstrip(".")
        lines.append(
            f"{measure} & {label} & {v['diff']:+.3f} & {v['t']:.2f} & {p_txt} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tau_table(rows: dict) -> str:
    if not rows:
        return "% threshold sensitivity not available\n"
    taus = sorted(rows)
    agents = ["dqn_nokg", "dqn_hard_all", "dqn_soft_all", "medkg_rl"]
    names = {
        "dqn_nokg": "DQN, no KG",
        "dqn_hard_all": "DQN, all-hard KG",
        "dqn_soft_all": "DQN, all-soft KG",
        "medkg_rl": "\\textbf{MedKG-RL}",
    }
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Sensitivity to $\\tau$, the shared-side-effect count above which an "
        "interaction counts as major. $\\tau$ defines the split in the simulator and in the "
        "agent's knowledge alike. Control rate, mean over 5 seeds, 1,200 episodes, 200 patients.}",
        "\\label{tab:tau}",
        "\\small",
        "\\setlength{\\tabcolsep}{8pt}",
        "\\begin{tabular}{l" + "r" * len(taus) + "}",
        "\\toprule",
        "Agent & " + " & ".join(f"$\\tau={t}$" for t in taus) + " \\\\",
        "\\midrule",
    ]
    for ag in agents:
        cells = [names[ag]]
        for t in taus:
            v = rows[t].get(ag)
            cells.append("--" if v is None else f"{v:.3f}")
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def kg_table(stats: dict) -> str:
    rows = [
        ("Conditions", stats["conditions"]),
        ("Drugs (action space)", stats["drugs"]),
        ("Indication edges", stats["indication_edges"]),
        ("Contraindication edges", stats["contraindication_edges"]),
        ("Major drug--drug interactions", stats["ddi_major"]),
        ("Minor drug--drug interactions", stats["ddi_minor"]),
    ]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{The clinical subgraph extracted from PrimeKG.}",
        "\\label{tab:kg}",
        "\\small",
        "\\begin{tabular}{lr}",
        "\\toprule",
        "Element & Count \\\\",
        "\\midrule",
    ]
    lines += [f"{n} & {v:,} \\\\" for n, v in rows]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=pathlib.Path, default=pathlib.Path("results"))
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("paper/tables"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((a.results / "summary.json").read_text())
    from .kg import MedicalKG

    stats = MedicalKG.load(pathlib.Path("data/kg/medkg.json")).stats()
    (a.out / "main.tex").write_text(main_table(summary))
    (a.out / "robustness.tex").write_text(robustness_table(summary))
    (a.out / "kg.tex").write_text(kg_table(stats))

    sig_path = a.results / "significance.json"
    if sig_path.exists():
        (a.out / "significance.tex").write_text(
            significance_table(json.loads(sig_path.read_text()))
        )

    import statistics
    from collections import defaultdict

    tau: dict[int, dict[str, float]] = defaultdict(dict)
    acc: dict[tuple, list[float]] = defaultdict(list)
    for f in sorted(a.results.glob("runs_tau*.json")):
        for r in json.loads(f.read_text()):
            if r.get("ddi_threshold"):
                acc[(r["ddi_threshold"], r["agent"])].append(r["metrics"]["control_rate"])
    # tau = 30 is the undamaged condition of the robustness study (same budget)
    for ag, row in summary["robustness"]["clean_0.0"].items():
        acc[(30, ag)] = [row["control_rate"]]
    for (t, ag), vals in acc.items():
        tau[t][ag] = statistics.mean(vals)
    if len(tau) > 1:
        (a.out / "tau.tex").write_text(tau_table(dict(tau)))
    print("wrote tables to", a.out)


if __name__ == "__main__":
    main()
