"""MedKG-Sim: a multi-stage treatment environment for multi-morbid patients.

The environment holds the *true* world. The agent sees only the knowledge
graph, which is deliberately an imperfect view of that world:

  * some KG indication edges are clinically ineffective in the world,
  * some effective drug-condition pairs are missing from the KG,
  * some true contraindications are missing from the KG,
  * every patient carries a hidden drug sensitivity and frailty.

This separation is what makes the robustness study meaningful: damaging the
agent's KG does not change the world it is scored in.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .kg import MedicalKG

STOP = -1

# ---- world parameters (reported in the paper) ----
P_KG_INDICATION_INEFFECTIVE = 0.20   # KG says it treats, world says it does not
P_LATENT_INDICATION = 0.03           # world effect with no KG edge
P_KG_CONTRA_TRUE = 0.90              # KG contraindication is genuine
P_LATENT_CONTRA = 0.02               # true contraindication missing from the KG
AE_BASE = 0.04                       # adverse-event floor
AE_PER_SIDE_EFFECT = 0.0022          # scaled by the drug's side-effect count
AE_CONTRA_MULT = 4.0
AE_DDI_MAJOR_MULT = 3.0
AE_DDI_MINOR_MULT = 1.4
RESPONSE_FAIL_THRESHOLD = 0.02       # below this a drug is discontinued
CONTROLLED = 0.35                    # severity under which a condition is controlled
ILLNESS_COST = 1.0                   # cost per stage of leaving disease uncontrolled


@dataclass
class World:
    """Ground truth. Built once from the full KG and shared by all agents."""

    kg: MedicalKG
    seed: int = 7
    efficacy: dict[tuple[str, str], float] = field(default_factory=dict, repr=False)
    contra: set[tuple[str, str]] = field(default_factory=set, repr=False)
    ae_rate: dict[str, float] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        rng = random.Random(self.seed)
        for c in self.kg.conditions:
            indicated = self.kg.indications.get(c, set())
            for d in self.kg.drugs:
                if d in indicated:
                    if rng.random() < P_KG_INDICATION_INEFFECTIVE:
                        val = rng.uniform(0.0, 0.04)
                    else:
                        val = rng.uniform(0.12, 0.45)
                elif rng.random() < P_LATENT_INDICATION:
                    val = rng.uniform(0.10, 0.35)
                else:
                    val = 0.0
                if val > 0:
                    self.efficacy[(d, c)] = val

            # sorted: set order varies between processes and would change the world
            for d in sorted(self.kg.contraindications.get(c, set())):
                if rng.random() < P_KG_CONTRA_TRUE:
                    self.contra.add((d, c))
            for d in self.kg.drugs:
                if (d, c) not in self.contra and rng.random() < P_LATENT_CONTRA:
                    self.contra.add((d, c))

        for d in self.kg.drugs:
            n = len(self.kg.side_effects.get(d, []))
            self.ae_rate[d] = min(0.45, AE_BASE + AE_PER_SIDE_EFFECT * n)

    def is_contraindicated(self, drug: str, conditions: list[str]) -> bool:
        return any((drug, c) in self.contra for c in conditions)


@dataclass
class Patient:
    conditions: list[str]
    severity: dict[str, float]
    sensitivity: dict[str, float]
    frailty: float

    @classmethod
    def sample(cls, world: World, rng: random.Random, n_min: int = 2, n_max: int = 4) -> "Patient":
        k = rng.randint(n_min, n_max)
        conds = rng.sample(world.kg.conditions, k)
        sev = {c: rng.uniform(0.50, 0.90) for c in conds}
        sens = {d: max(0.15, rng.gauss(1.0, 0.42)) for d in world.kg.drugs}
        return cls(conds, sev, sens, max(0.4, rng.gauss(1.0, 0.3)))


class TreatmentEnv:
    """Up to ``horizon`` treatment stages for one patient.

    Action space: index into ``kg.drugs``, plus ``n_drugs`` meaning "stop".
    """

    def __init__(
        self,
        world: World,
        agent_kg: MedicalKG | None = None,
        horizon: int = 8,
        seed: int = 0,
        shaping_beta: float = 0.0,
        minor_ddi_penalty: float = 0.0,
        soft_safety_penalty: float = 0.0,
    ) -> None:
        self.world = world
        self.kg = agent_kg if agent_kg is not None else world.kg
        self.horizon = horizon
        self.rng = random.Random(seed)
        self.shaping_beta = shaping_beta
        self.minor_ddi_penalty = minor_ddi_penalty
        self.soft_safety_penalty = soft_safety_penalty
        self.drugs = world.kg.drugs
        self.n_drugs = len(self.drugs)
        self.n_actions = self.n_drugs
        self.conditions = world.kg.conditions
        self.obs_dim = 2 * len(self.conditions) + 2 * self.n_drugs + 3

    # ---------------- episode ----------------

    def reset(self, patient: Patient | None = None) -> list[float]:
        self.patient = patient or Patient.sample(self.world, self.rng)
        self.regimen: list[str] = []
        self.failed: list[str] = []
        self.stage = 0
        self.adverse_events = 0
        self.unsafe_actions = 0
        self.trace: list[dict] = []
        self.initial_severity = dict(self.patient.severity)
        return self.observe()

    def observe(self) -> list[float]:
        v: list[float] = []
        for c in self.conditions:
            v.append(self.patient.severity.get(c, 0.0))
        for c in self.conditions:
            v.append(1.0 if c in self.patient.conditions else 0.0)
        reg = set(self.regimen)
        fail = set(self.failed)
        for d in self.drugs:
            v.append(1.0 if d in reg else 0.0)
        for d in self.drugs:
            v.append(1.0 if d in fail else 0.0)
        v.append(self.stage / self.horizon)
        v.append(min(self.adverse_events, 5) / 5.0)
        v.append(len(self.regimen) / 6.0)
        return v

    def action_mask(self, shield: bool = True) -> list[bool]:
        """True where the action is permitted. Index ``n_drugs`` is 'stop'."""
        mask = [False] * self.n_actions
        if shield:
            allowed = set(self.kg.allowed_actions(self.patient.conditions, self.regimen))
            tried = set(self.regimen) | set(self.failed)
            for i, d in enumerate(self.drugs):
                if d in allowed and d not in tried:
                    mask[i] = True
            if not any(mask):
                # shield left nothing: allow any untried drug so the episode
                # can continue, and let the reward handle the risk.
                for i, d in enumerate(self.drugs):
                    mask[i] = d not in tried
        else:
            tried = set(self.regimen) | set(self.failed)
            for i, d in enumerate(self.drugs):
                mask[i] = d not in tried
        return mask

    def drug_index_of(self, drug: str) -> int:
        return self.world.kg.drug_index[drug]

    def kg_candidate_mask(self) -> list[bool]:
        """Efficacy-only mask (no safety), used by the 'mask everything' ablation."""
        cand = self.kg.candidates(self.patient.conditions)
        tried = set(self.regimen) | set(self.failed)
        mask = [d in cand and d not in tried for d in self.drugs]
        if not any(mask):
            mask = [d not in tried for d in self.drugs]
        return mask

    def step(self, action: int) -> tuple[list[float], float, bool, dict]:
        self.stage += 1
        info: dict = {"stage": self.stage}

        drug = self.drugs[action]
        info["action"] = drug
        before = dict(self.patient.severity)
        before_regimen = list(self.regimen)

        # --- true safety violations ---
        true_contra = self.world.is_contraindicated(drug, self.patient.conditions)
        major = [o for o in self.regimen if self.world.kg.interacts(drug, o) == "major"]
        minor = [o for o in self.regimen if self.world.kg.interacts(drug, o) == "minor"]
        unsafe = bool(true_contra or major)
        if unsafe:
            self.unsafe_actions += 1
        info["unsafe"] = unsafe
        info["true_contraindicated"] = true_contra
        info["major_interactions"] = major

        # --- efficacy ---
        total_drop = 0.0
        per_condition = {}
        for c in self.patient.conditions:
            eff = self.world.efficacy.get((drug, c), 0.0)
            if eff <= 0:
                continue
            sev = self.patient.severity[c]
            drop = eff * self.patient.sensitivity[drug] * (0.55 + 0.45 * sev)
            drop = min(drop, sev)
            self.patient.severity[c] = max(0.0, sev - drop)
            total_drop += drop
            per_condition[c] = round(drop, 4)
        info["severity_drop"] = round(total_drop, 4)
        info["per_condition"] = per_condition

        # --- adverse event ---
        p = self.world.ae_rate[drug] * self.patient.frailty
        if true_contra:
            p *= AE_CONTRA_MULT
        p *= AE_DDI_MAJOR_MULT ** len(major)
        p *= AE_DDI_MINOR_MULT ** len(minor)
        ae = self.rng.random() < min(0.95, p)
        if ae:
            self.adverse_events += 1
            for c in self.patient.conditions:
                self.patient.severity[c] = min(1.0, self.patient.severity[c] + 0.05)
        info["adverse_event"] = ae

        # --- regimen bookkeeping: stop a drug that did not work ---
        if total_drop >= RESPONSE_FAIL_THRESHOLD and not ae:
            self.regimen.append(drug)
        else:
            self.failed.append(drug)
        info["regimen"] = list(self.regimen)

        # --- reward (true objective) ---
        reward = 10.0 * total_drop
        reward -= 2.0 * ae
        reward -= 5.0 * unsafe
        reward -= 0.15 * len(self.regimen)
        reward -= ILLNESS_COST * (
            sum(self.patient.severity.values()) / len(self.patient.severity)
        )

        controlled = all(v < CONTROLLED for v in self.patient.severity.values())
        done = controlled or self.stage >= self.horizon
        if controlled:
            reward += 5.0
        info["controlled"] = controlled
        info["true_reward"] = reward

        # --- soft KG shaping (training signal only) ---
        shaped = reward
        if self.shaping_beta:
            shaped += self.shaping_beta * self.kg.efficacy_prior(drug, self.patient.conditions)
        if self.minor_ddi_penalty:
            shaped -= self.minor_ddi_penalty * len(
                self.kg.minor_interactions(drug, self.regimen)
            )
        if self.soft_safety_penalty:
            # The KG's safety warnings as a penalty instead of a hard block.
            n_warn = len(self.kg.blocked(drug, self.patient.conditions, before_regimen))
            shaped -= self.soft_safety_penalty * n_warn
        info["shaped_reward"] = shaped
        info["severity_before"] = {k: round(v, 3) for k, v in before.items()}
        info["severity_after"] = {k: round(v, 3) for k, v in self.patient.severity.items()}
        self.trace.append(info)
        return self.observe(), shaped, done, info

    # ---------------- episode summary ----------------

    def summary(self) -> dict:
        sev = self.patient.severity
        start = self.initial_severity
        return {
            "controlled": all(v < CONTROLLED for v in sev.values()),
            "n_controlled": sum(1 for v in sev.values() if v < CONTROLLED),
            "n_conditions": len(self.patient.conditions),
            "severity_reduction": sum(start[c] - sev[c] for c in sev) / len(sev),
            "adverse_events": self.adverse_events,
            "unsafe_actions": self.unsafe_actions,
            "stages": self.stage,
            "regimen_size": len(self.regimen),
        }


def make_cohort(world: World, n: int, seed: int) -> list[Patient]:
    rng = random.Random(seed)
    return [Patient.sample(world, rng) for _ in range(n)]
