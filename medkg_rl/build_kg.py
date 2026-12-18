"""Build the MedKG-RL clinical knowledge graph from PrimeKG.

Extracts the disease/drug/phenotype subgraph needed for treatment-pathway
discovery and writes a compact artifact used by the simulator, the agents and
the web app.

Usage:
    python -m medkg_rl.build_kg --primekg data/primekg/kg.csv --out data/kg
"""

from __future__ import annotations

import argparse
import json
import pathlib

import pandas as pd

# Chronic, multi-morbid conditions with good drug coverage in PrimeKG.
# Each entry maps a short clinical label to the PrimeKG disease node names that
# represent it (PrimeKG keeps several near-synonymous disease nodes).
CONDITIONS: dict[str, list[str]] = {
    "hypertension": ["hypertension", "hypertensive disorder"],
    "type_2_diabetes": ["type 2 diabetes mellitus", "diabetes mellitus (disease)"],
    "heart_failure": ["congestive heart failure"],
    "asthma": ["asthma", "allergic asthma", "intrinsic asthma"],
    "depression": ["major depressive disorder", "unipolar depression", "endogenous depression"],
    "osteoarthritis": ["osteoarthritis", "arthropathy"],
    "rheumatoid_arthritis": ["rheumatoid arthritis"],
    "gerd": ["gastroesophageal reflux disease", "peptic esophagitis"],
    "epilepsy": ["epilepsy"],
    "osteoporosis": ["osteoporosis", "postmenopausal osteoporosis"],
    "anxiety_disorder": ["anxiety disorder", "neurotic disorder"],
    "copd": ["chronic obstructive pulmonary disease", "bronchitis"],
}

# Relations we keep from PrimeKG.
EFFICACY_RELATIONS = ("indication", "off-label use")
SAFETY_RELATIONS = ("contraindication",)


def _load(primekg: pathlib.Path) -> pd.DataFrame:
    cols = ["relation", "display_relation", "x_type", "x_name", "y_type", "y_name"]
    df = pd.read_csv(primekg, usecols=cols, low_memory=False)
    return df


def build(primekg: pathlib.Path, out: pathlib.Path) -> dict:
    df = _load(primekg)

    # ---- diseases -------------------------------------------------------
    name_to_condition: dict[str, str] = {}
    for cond, names in CONDITIONS.items():
        for n in names:
            name_to_condition[n] = cond
    known = set(name_to_condition)
    present = set(df.loc[df.x_type == "disease", "x_name"]) | set(
        df.loc[df.y_type == "disease", "y_name"]
    )
    missing = sorted(known - present)

    def disease_edges(relations: tuple[str, ...]) -> pd.DataFrame:
        m = df.relation.isin(relations) & (df.x_type == "disease") & (df.y_type == "drug")
        sub = df.loc[m, ["relation", "x_name", "y_name"]].copy()
        sub = sub[sub.x_name.isin(known)]
        sub["condition"] = sub.x_name.map(name_to_condition)
        return sub.rename(columns={"y_name": "drug"})[["condition", "drug", "relation"]]

    efficacy = disease_edges(EFFICACY_RELATIONS).drop_duplicates()
    # A drug counts as indicated for a condition if any synonym node links it.
    indications = (
        efficacy[efficacy.relation == "indication"]
        .groupby("condition")["drug"]
        .apply(lambda s: sorted(set(s)))
        .to_dict()
    )
    offlabel = (
        efficacy[efficacy.relation == "off-label use"]
        .groupby("condition")["drug"]
        .apply(lambda s: sorted(set(s)))
        .to_dict()
    )

    # ---- action space ---------------------------------------------------
    drugs = sorted({d for ds in indications.values() for d in ds})
    drug_set = set(drugs)

    # ---- contraindications ---------------------------------------------
    contra_all = disease_edges(SAFETY_RELATIONS)
    contra_all = contra_all[contra_all.drug.isin(drug_set)]
    contraindications = (
        contra_all.groupby("condition")["drug"].apply(lambda s: sorted(set(s))).to_dict()
    )

    # ---- drug-drug interactions ----------------------------------------
    ddi = df[(df.relation == "drug_drug") & df.x_name.isin(drug_set) & df.y_name.isin(drug_set)]
    ddi_pairs = sorted({tuple(sorted(p)) for p in zip(ddi.x_name, ddi.y_name) if p[0] != p[1]})

    # ---- side effects ---------------------------------------------------
    se = df[(df.relation == "drug_effect") & (df.x_type == "drug") & df.x_name.isin(drug_set)]
    side_effects = se.groupby("x_name")["y_name"].apply(lambda s: sorted(set(s))).to_dict()

    # ---- drug targets (used for KG feature vectors) ---------------------
    tg = df[
        (df.relation == "drug_protein")
        & (df.x_type == "drug")
        & (df.display_relation == "target")
        & df.x_name.isin(drug_set)
    ]
    targets = tg.groupby("x_name")["y_name"].apply(lambda s: sorted(set(s))).to_dict()

    # ---- disease phenotypes (used for explanations) ---------------------
    ph = df[
        (df.relation == "disease_phenotype_positive")
        & (df.x_type == "disease")
        & df.x_name.isin(known)
    ].copy()
    ph["condition"] = ph.x_name.map(name_to_condition)
    phenotypes = (
        ph.groupby("condition")["y_name"].apply(lambda s: sorted(set(s))[:40]).to_dict()
    )

    kg = {
        "conditions": sorted(CONDITIONS),
        "condition_synonyms": CONDITIONS,
        "missing_disease_nodes": missing,
        "drugs": drugs,
        "indications": indications,
        "off_label": {k: [d for d in v if d in drug_set] for k, v in offlabel.items()},
        "contraindications": contraindications,
        "ddi_pairs": [list(p) for p in ddi_pairs],
        "side_effects": {d: side_effects.get(d, []) for d in drugs},
        "targets": {d: targets.get(d, []) for d in drugs},
        "phenotypes": phenotypes,
    }

    out.mkdir(parents=True, exist_ok=True)
    (out / "medkg.json").write_text(json.dumps(kg))

    stats = {
        "conditions": len(kg["conditions"]),
        "drugs": len(drugs),
        "indication_edges": sum(len(v) for v in indications.values()),
        "off_label_edges": sum(len(v) for v in kg["off_label"].values()),
        "contraindication_edges": sum(len(v) for v in contraindications.values()),
        "ddi_pairs": len(ddi_pairs),
        "side_effect_edges": sum(len(v) for v in kg["side_effects"].values()),
        "target_edges": sum(len(v) for v in kg["targets"].values()),
        "missing_disease_nodes": missing,
        "drugs_per_condition": {k: len(v) for k, v in sorted(indications.items())},
    }
    (out / "kg_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--primekg", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/kg"))
    a = p.parse_args()
    stats = build(a.primekg, a.out)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
