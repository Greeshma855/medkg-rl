"""Generate the paper's LaTeX tables from results/summary.json."""

from __future__ import annotations

import argparse
import json
import pathlib

from .analyze import ORDER

ROWS = [
    ("control_rate", "Control rate", 3, True),
    ("conditions_controlled", "Conditions controlled", 3, True),
    ("severity_reduction", "Severity reduction", 3, True),
    ("adverse_events", "Adverse events", 2, False),
    ("unsafe_actions", "Unsafe prescriptions", 3, False),
    ("stages", "Stages used", 2, False),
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
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Held-out performance on 300 simulated multi-morbid patients, "
        "mean $\\pm$ s.d. over 5 seeds. Arrows give the preferred direction. "
        "Best value in each column is bold.}",
        "\\label{tab:main}",
        "\\small",
        "\\begin{tabular}{l" + "r" * len(ROWS) + "}",
        "\\toprule",
        head.replace("Control rate", "Control rate $\\uparrow$")
        .replace("Conditions controlled", "Cond.\\ controlled $\\uparrow$")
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
            lines.append("\\midrule\n\\multicolumn{8}{l}{\\emph{Ablations of MedKG-RL}} \\\\")
        cells = [SHORT.get(k, k)]
        for metric, _, dp, _ in ROWS:
            m = main[k][metric]["mean"]
            s = main[k][metric]["sd"]
            cell = f"{m:.{dp}f}\\,$\\pm$\\,{s:.{dp}f}"
            if best[metric] == k:
                cell = "\\textbf{" + cell + "}"
            cells.append(cell)
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    return "\n".join(lines)


def robustness_table(summary: dict) -> str:
    rob = summary.get("robustness", {})
    if not rob:
        return "% robustness results not available\n"
    agents = ["dqn_hard_all", "dqn_soft_all", "medkg_rl"]
    modes = [
        ("delete", "Edges missing at random"),
        ("corrupt", "Edges rewired at random"),
        ("bias", "Effective therapies missing"),
    ]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Control rate (higher is better) and unsafe prescriptions per "
        "patient (lower is better) as the agent's knowledge graph is damaged while "
        "the simulated world keeps the truth. Mean over 3 seeds.}",
        "\\label{tab:robust}",
        "\\small",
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
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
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
    print("wrote tables to", a.out)


if __name__ == "__main__":
    main()
