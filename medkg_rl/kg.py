"""Knowledge-graph layer: candidate retrieval, safety tiers, explanations.

The KG is used at three tiers of reliability, which is the core design claim of
MedKG-RL:

  tier 1 (hard)  disease-drug contraindication edges      -> action is removed
  tier 2 (hard)  major drug-drug interactions             -> action is removed
  tier 3 (soft)  minor drug-drug interactions             -> reward penalty
  efficacy (soft) indication / off-label edges            -> reward shaping only

Major vs minor DDI: PrimeKG carries no severity for its drug-drug edges, so we
derive a transparent proxy -- an interacting pair is *major* when the two drugs
share at least ``ddi_major_threshold`` side-effect phenotypes (additive
toxicity). The threshold is a reported hyper-parameter and the paper includes a
sensitivity analysis over it.
"""

from __future__ import annotations

import json
import pathlib
import random
from dataclasses import dataclass, field

DEFAULT_DDI_MAJOR_THRESHOLD = 30


@dataclass
class MedicalKG:
    """The clinical knowledge graph the agent is allowed to see."""

    conditions: list[str]
    drugs: list[str]
    indications: dict[str, set[str]]
    off_label: dict[str, set[str]]
    contraindications: dict[str, set[str]]
    ddi_major: set[tuple[str, str]]
    ddi_minor: set[tuple[str, str]]
    side_effects: dict[str, list[str]]
    targets: dict[str, list[str]]
    phenotypes: dict[str, list[str]]
    ddi_major_threshold: int = DEFAULT_DDI_MAJOR_THRESHOLD

    drug_index: dict[str, int] = field(init=False, repr=False)
    condition_index: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.drug_index = {d: i for i, d in enumerate(self.drugs)}
        self.condition_index = {c: i for i, c in enumerate(self.conditions)}
        self.major_neighbors = {d: set() for d in self.drugs}
        for a, b in self.ddi_major:
            if a in self.major_neighbors:
                self.major_neighbors[a].add(b)
            if b in self.major_neighbors:
                self.major_neighbors[b].add(a)
        self.minor_neighbors = {d: set() for d in self.drugs}
        for a, b in self.ddi_minor:
            if a in self.minor_neighbors:
                self.minor_neighbors[a].add(b)
            if b in self.minor_neighbors:
                self.minor_neighbors[b].add(a)
        self._prior_cache: dict[tuple[str, ...], list[float]] = {}
        self._contra_cache: dict[tuple[str, ...], set[str]] = {}

    def contra_set(self, conditions: list[str]) -> set[str]:
        key = tuple(sorted(conditions))
        hit = self._contra_cache.get(key)
        if hit is None:
            hit = set()
            for c in conditions:
                hit |= self.contraindications.get(c, set())
            self._contra_cache[key] = hit
        return hit

    def prior_vector(self, conditions: list[str]) -> list[float]:
        """Soft efficacy prior for every drug, cached per condition set."""
        key = tuple(sorted(conditions))
        hit = self._prior_cache.get(key)
        if hit is None:
            hit = [self.efficacy_prior(d, conditions) for d in self.drugs]
            self._prior_cache[key] = hit
        return hit

    def safety_mask(self, conditions: list[str], regimen: list[str], tried: set[str]) -> list[bool]:
        """Tier 1 + tier 2 shield over the whole drug list (fast path)."""
        contra = self.contra_set(conditions)
        major = set()
        for o in regimen:
            major |= self.major_neighbors.get(o, set())
        return [
            (d not in tried) and (d not in contra) and (d not in major) for d in self.drugs
        ]

    # ---------------- construction ----------------

    @classmethod
    def load(
        cls,
        path: str | pathlib.Path = "data/kg/medkg.json",
        ddi_major_threshold: int = DEFAULT_DDI_MAJOR_THRESHOLD,
    ) -> "MedicalKG":
        raw = json.loads(pathlib.Path(path).read_text())
        se = {d: raw["side_effects"].get(d, []) for d in raw["drugs"]}
        se_sets = {d: set(v) for d, v in se.items()}

        major: set[tuple[str, str]] = set()
        minor: set[tuple[str, str]] = set()
        for a, b in raw["ddi_pairs"]:
            key = (a, b) if a < b else (b, a)
            shared = len(se_sets.get(a, set()) & se_sets.get(b, set()))
            (major if shared >= ddi_major_threshold else minor).add(key)

        return cls(
            conditions=raw["conditions"],
            drugs=raw["drugs"],
            indications={c: set(v) for c, v in raw["indications"].items()},
            off_label={c: set(v) for c, v in raw.get("off_label", {}).items()},
            contraindications={c: set(v) for c, v in raw["contraindications"].items()},
            ddi_major=major,
            ddi_minor=minor,
            side_effects=se,
            targets=raw["targets"],
            phenotypes=raw.get("phenotypes", {}),
            ddi_major_threshold=ddi_major_threshold,
        )

    # ---------------- queries ----------------

    @staticmethod
    def _key(a: str, b: str) -> tuple[str, str]:
        return (a, b) if a < b else (b, a)

    def interacts(self, a: str, b: str) -> str | None:
        """Return 'major', 'minor' or None for a drug pair."""
        k = self._key(a, b)
        if k in self.ddi_major:
            return "major"
        if k in self.ddi_minor:
            return "minor"
        return None

    def candidates(self, conditions: list[str]) -> set[str]:
        """Drugs the KG believes treat at least one active condition."""
        out: set[str] = set()
        for c in conditions:
            out |= self.indications.get(c, set())
        return out

    def contraindicated(self, drug: str, conditions: list[str]) -> list[str]:
        """Conditions of this patient for which the drug is contraindicated."""
        return [c for c in conditions if drug in self.contraindications.get(c, set())]

    def blocked(self, drug: str, conditions: list[str], regimen: list[str]) -> list[dict]:
        """Hard-block reasons (tier 1 and tier 2). Empty list means allowed."""
        reasons: list[dict] = []
        for c in self.contraindicated(drug, conditions):
            reasons.append({"type": "contraindication", "drug": drug, "condition": c})
        for other in regimen:
            if other != drug and self.interacts(drug, other) == "major":
                reasons.append({"type": "major_interaction", "drug": drug, "with": other})
        return reasons

    def minor_interactions(self, drug: str, regimen: list[str]) -> list[str]:
        return [o for o in regimen if o != drug and self.interacts(drug, o) == "minor"]

    def allowed_actions(self, conditions: list[str], regimen: list[str]) -> list[str]:
        """Tier 1 + tier 2 shield applied to the KG candidate set."""
        return sorted(
            d
            for d in self.candidates(conditions)
            if d not in regimen and not self.blocked(d, conditions, regimen)
        )

    def efficacy_prior(self, drug: str, conditions: list[str]) -> float:
        """Soft efficacy signal: how many active conditions the KG says it treats."""
        hits = sum(1 for c in conditions if drug in self.indications.get(c, set()))
        hits += 0.5 * sum(1 for c in conditions if drug in self.off_label.get(c, set()))
        return hits / max(len(conditions), 1)

    # ---------------- explanations ----------------

    def explain(self, drug: str, conditions: list[str], regimen: list[str]) -> dict:
        """KG paths supporting a recommendation plus the risks it carries."""
        supports = [
            {
                "path": [c, "indication", drug],
                "text": f"{drug} is an indicated treatment for {c.replace('_', ' ')}",
            }
            for c in conditions
            if drug in self.indications.get(c, set())
        ]
        supports += [
            {
                "path": [c, "off-label use", drug],
                "text": f"{drug} is used off-label for {c.replace('_', ' ')}",
            }
            for c in conditions
            if drug in self.off_label.get(c, set())
        ]
        tgt = self.targets.get(drug, [])[:5]
        if tgt:
            supports.append(
                {
                    "path": [drug, "target", *tgt],
                    "text": f"{drug} acts on {', '.join(tgt)}",
                }
            )
        risks = [
            {
                "path": [drug, "minor interaction", o],
                "text": f"Minor interaction with {o} already in the regimen",
            }
            for o in self.minor_interactions(drug, regimen)
        ]
        return {
            "drug": drug,
            "supports": supports,
            "risks": risks,
            "side_effects": self.side_effects.get(drug, [])[:8],
        }

    def why_not(self, conditions: list[str], regimen: list[str], limit: int = 8) -> list[dict]:
        """Drugs the shield removed, with the KG reason for each."""
        out = []
        for d in sorted(self.candidates(conditions)):
            if d in regimen:
                continue
            reasons = self.blocked(d, conditions, regimen)
            if reasons:
                out.append(
                    {
                        "drug": d,
                        "reasons": reasons,
                        "text": "; ".join(
                            (
                                f"contraindicated in {r['condition'].replace('_', ' ')}"
                                if r["type"] == "contraindication"
                                else f"major interaction with {r['with']}"
                            )
                            for r in reasons
                        ),
                    }
                )
        return out[:limit]

    # ---------------- robustness study ----------------

    def degrade(self, fraction: float, mode: str = "delete", seed: int = 0) -> "MedicalKG":
        """Return a copy of the KG with a fraction of its edges damaged.

        mode='delete'  : edges are removed (incomplete knowledge)
        mode='corrupt' : edges are rewired to random endpoints (wrong knowledge)

        The simulator keeps the true graph, so this measures how each way of
        using the KG behaves when the agent's knowledge is unreliable.
        """
        rng = random.Random(seed)

        def damage_map(m: dict[str, set[str]]) -> dict[str, set[str]]:
            out: dict[str, set[str]] = {}
            for c, ds in m.items():
                kept = set()
                for d in sorted(ds):  # fixed order, so damage is reproducible
                    if rng.random() >= fraction:
                        kept.add(d)
                    elif mode == "corrupt":
                        kept.add(rng.choice(self.drugs))
                out[c] = kept
            return out

        def damage_pairs(ps: set[tuple[str, str]]) -> set[tuple[str, str]]:
            out = set()
            for p in sorted(ps):
                if rng.random() >= fraction:
                    out.add(p)
                elif mode == "corrupt":
                    out.add(self._key(rng.choice(self.drugs), rng.choice(self.drugs)))
            return out

        return MedicalKG(
            conditions=list(self.conditions),
            drugs=list(self.drugs),
            indications=damage_map(self.indications),
            off_label=damage_map(self.off_label),
            contraindications=damage_map(self.contraindications),
            ddi_major=damage_pairs(self.ddi_major),
            ddi_minor=damage_pairs(self.ddi_minor),
            side_effects=self.side_effects,
            targets=self.targets,
            phenotypes=self.phenotypes,
            ddi_major_threshold=self.ddi_major_threshold,
        )

    def degrade_biased(
        self, efficacy: dict, fraction: float, seed: int = 0
    ) -> "MedicalKG":
        """Delete the indication edges that point at the most effective drugs.

        Real knowledge bases lag practice: the therapies they are most likely
        to be missing are the newer, more effective ones, not a random sample.
        This damage mode removes, for each condition, the ``fraction`` of its
        indicated drugs with the highest true efficacy. Safety edges are left
        intact so that the efficacy channel is isolated.
        """
        rng = random.Random(seed)
        new_ind: dict[str, set[str]] = {}
        for c, ds in self.indications.items():
            ranked = sorted(ds, key=lambda d: (-efficacy.get((d, c), 0.0), d))
            n_drop = int(round(fraction * len(ranked)))
            new_ind[c] = set(ranked[n_drop:])
        return MedicalKG(
            conditions=list(self.conditions),
            drugs=list(self.drugs),
            indications=new_ind,
            off_label={c: set(v) for c, v in self.off_label.items()},
            contraindications={c: set(v) for c, v in self.contraindications.items()},
            ddi_major=set(self.ddi_major),
            ddi_minor=set(self.ddi_minor),
            side_effects=self.side_effects,
            targets=self.targets,
            phenotypes=self.phenotypes,
            ddi_major_threshold=self.ddi_major_threshold,
        )

    def coverage(self, efficacy: dict, threshold: float = 0.2) -> float:
        """Share of conditions whose KG candidate set still holds an effective drug."""
        ok = 0
        for c in self.conditions:
            if any(efficacy.get((d, c), 0.0) >= threshold for d in self.indications.get(c, set())):
                ok += 1
        return ok / len(self.conditions)

    def stats(self) -> dict:
        return {
            "conditions": len(self.conditions),
            "drugs": len(self.drugs),
            "indication_edges": sum(len(v) for v in self.indications.values()),
            "contraindication_edges": sum(len(v) for v in self.contraindications.values()),
            "ddi_major": len(self.ddi_major),
            "ddi_minor": len(self.ddi_minor),
            "ddi_major_threshold": self.ddi_major_threshold,
        }
