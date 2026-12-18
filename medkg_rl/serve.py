"""FastAPI backend for the MedKG-RL clinical decision-support interface.

Run:
    uvicorn medkg_rl.serve:app --reload
"""

from __future__ import annotations

import copy
import json
import pathlib
import uuid

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agents import AGENTS, QNet
from .env import CONTROLLED, Patient, TreatmentEnv, World
from .kg import MedicalKG

ROOT = pathlib.Path(__file__).resolve().parent.parent
KG_PATH = ROOT / "data" / "kg" / "medkg.json"
POLICY_PATH = ROOT / "data" / "policy.pt"
WEB_DIR = ROOT / "web"

app = FastAPI(title="MedKG-RL", version="1.0")

kg = MedicalKG.load(KG_PATH)
world = World(kg)
_cfg = AGENTS["medkg_rl"]

_policy: QNet | None = None
_policy_meta: dict = {}
if POLICY_PATH.exists():
    ckpt = torch.load(POLICY_PATH, map_location="cpu", weights_only=False)
    _policy = QNet(ckpt["obs_dim"], ckpt["n_actions"])
    _policy.load_state_dict(ckpt["state_dict"])
    _policy.eval()
    _policy_meta = {
        "agent": ckpt.get("agent"),
        "episodes": ckpt.get("episodes"),
        "metrics": ckpt.get("metrics", {}),
    }

SESSIONS: dict[str, TreatmentEnv] = {}


# ---------------------------------------------------------------- models


class PatientSpec(BaseModel):
    conditions: dict[str, float] = Field(
        ..., description="condition name -> severity in [0, 1]"
    )


class ApplySpec(BaseModel):
    drug: str


# ---------------------------------------------------------------- helpers


def _env_or_404(session: str) -> TreatmentEnv:
    env = SESSIONS.get(session)
    if env is None:
        raise HTTPException(404, "Unknown session")
    return env


def _state(session: str, env: TreatmentEnv) -> dict:
    return {
        "session": session,
        "stage": env.stage,
        "horizon": env.horizon,
        "severity": {c: round(v, 3) for c, v in env.patient.severity.items()},
        "initial_severity": {c: round(v, 3) for c, v in env.initial_severity.items()},
        "regimen": env.regimen,
        "discontinued": env.failed,
        "adverse_events": env.adverse_events,
        "unsafe_actions": env.unsafe_actions,
        "controlled": all(v < CONTROLLED for v in env.patient.severity.values()),
        "controlled_threshold": CONTROLLED,
        "trace": env.trace,
    }


# ---------------------------------------------------------------- routes


@app.get("/api/meta")
def meta() -> dict:
    return {
        "conditions": kg.conditions,
        "kg": kg.stats(),
        "policy": _policy_meta,
        "policy_loaded": _policy is not None,
    }


@app.get("/api/condition/{condition}")
def condition_info(condition: str) -> dict:
    if condition not in kg.condition_index:
        raise HTTPException(404, "Unknown condition")
    return {
        "condition": condition,
        "indicated_drugs": sorted(kg.indications.get(condition, set())),
        "contraindicated_drugs": sorted(kg.contraindications.get(condition, set())),
        "phenotypes": kg.phenotypes.get(condition, [])[:20],
    }


@app.post("/api/session")
def new_session(spec: PatientSpec) -> dict:
    unknown = [c for c in spec.conditions if c not in kg.condition_index]
    if unknown:
        raise HTTPException(400, f"Unknown conditions: {unknown}")
    if not spec.conditions:
        raise HTTPException(400, "At least one condition is required")
    conds = list(spec.conditions)
    import random as _r

    rng = _r.Random(abs(hash(tuple(sorted(spec.conditions.items())))) % (2**31))
    base = Patient.sample(world, rng)
    patient = Patient(
        conditions=conds,
        severity={c: float(min(1.0, max(0.0, v))) for c, v in spec.conditions.items()},
        sensitivity=base.sensitivity,
        frailty=base.frailty,
    )
    env = TreatmentEnv(world, agent_kg=kg, seed=rng.randint(0, 10**6))
    env.reset(copy.deepcopy(patient))
    sid = uuid.uuid4().hex[:12]
    SESSIONS[sid] = env
    return _state(sid, env)


@app.get("/api/session/{session}")
def get_session(session: str) -> dict:
    return _state(session, _env_or_404(session))


@app.get("/api/session/{session}/recommend")
def recommend(session: str, k: int = 5) -> dict:
    env = _env_or_404(session)
    conds = env.patient.conditions
    mask = [
        (d not in set(env.regimen) | set(env.failed))
        and not kg.blocked(d, conds, env.regimen)
        for d in env.drugs
    ]
    allowed = [i for i, m in enumerate(mask) if m]
    if not allowed:
        return {"options": [], "blocked": kg.why_not(conds, env.regimen), "note": "No safe untried drug remains."}

    prior = kg.prior_vector(conds)
    if _policy is not None:
        with torch.no_grad():
            q = _policy(torch.tensor(env.observe(), dtype=torch.float32).unsqueeze(0)).squeeze(0)
        # Score exactly as the trained policy acts: learned value plus the soft
        # KG efficacy prior. Showing raw Q would not be what the agent does.
        qvals = {i: float(q[i]) for i in allowed}
        scores = {i: qvals[i] + _cfg.prior_alpha * prior[i] for i in allowed}
    else:
        qvals = {i: 0.0 for i in allowed}
        scores = {i: prior[i] for i in allowed}

    ranked = sorted(allowed, key=lambda i: scores[i], reverse=True)[:k]
    options = []
    for rank, i in enumerate(ranked, 1):
        drug = env.drugs[i]
        ex = kg.explain(drug, conds, env.regimen)
        if not ex["supports"] or all(
            s["path"][1] == "target" for s in ex["supports"]
        ):
            ex["supports"].insert(
                0,
                {
                    "path": [drug],
                    "text": (
                        "No indication edge for this patient's conditions: "
                        "proposed from the learned policy, not from the graph"
                    ),
                    "kind": "no_kg_support",
                },
            )
        ex.update(
            {
                "rank": rank,
                "score": round(scores[i], 3),
                "q_value": round(qvals[i], 3),
                "efficacy_prior": round(prior[i], 3),
                "n_side_effects": len(kg.side_effects.get(drug, [])),
                "minor_interactions": kg.minor_interactions(drug, env.regimen),
            }
        )
        options.append(ex)
    return {
        "options": options,
        "blocked": kg.why_not(conds, env.regimen),
        "n_allowed": len(allowed),
        "n_candidates": len(kg.candidates(conds)),
    }


@app.post("/api/session/{session}/apply")
def apply(session: str, spec: ApplySpec) -> dict:
    env = _env_or_404(session)
    if spec.drug not in kg.drug_index:
        raise HTTPException(400, "Unknown drug")
    idx = env.drug_index_of(spec.drug)
    _, _, done, info = env.step(idx)
    out = _state(session, env)
    out["last"] = info
    out["done"] = done
    return out


@app.get("/api/results")
def results() -> dict:
    path = ROOT / "results" / "summary.json"
    if not path.exists():
        return {"available": False}
    return {"available": True, **json.loads(path.read_text())}


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")
