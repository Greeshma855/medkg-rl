"""Checks that the KG layer and the environment behave as the paper claims."""

from __future__ import annotations

import pathlib
import random

import pytest

from medkg_rl.agents import AGENTS, build_agent
from medkg_rl.env import TreatmentEnv, World, make_cohort
from medkg_rl.kg import MedicalKG

KG_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "kg" / "medkg.json"
pytestmark = pytest.mark.skipif(not KG_PATH.exists(), reason="run build_kg first")


@pytest.fixture(scope="module")
def kg() -> MedicalKG:
    return MedicalKG.load(KG_PATH)


@pytest.fixture(scope="module")
def world(kg: MedicalKG) -> World:
    return World(kg)


def test_kg_tiers_are_disjoint(kg: MedicalKG) -> None:
    assert not (kg.ddi_major & kg.ddi_minor)
    assert kg.ddi_major and kg.ddi_minor


def test_shield_removes_contraindicated_drugs(kg: MedicalKG) -> None:
    cond = next(c for c in kg.conditions if kg.contraindications.get(c))
    bad = next(iter(kg.contraindications[cond]))
    assert bad not in kg.allowed_actions([cond], [])
    assert kg.blocked(bad, [cond], [])


def test_shield_removes_major_interactions(kg: MedicalKG) -> None:
    a, b = next(iter(kg.ddi_major))
    reasons = kg.blocked(a, [], [b])
    assert any(r["type"] == "major_interaction" for r in reasons)
    assert kg.interacts(a, b) == "major"


def test_minor_interaction_is_not_blocked(kg: MedicalKG) -> None:
    a, b = next(iter(kg.ddi_minor))
    assert not any(r["type"] == "major_interaction" for r in kg.blocked(a, [], [b]))
    assert b in kg.minor_interactions(a, [b])


def test_degrade_only_removes_edges(kg: MedicalKG) -> None:
    damaged = kg.degrade(0.5, mode="delete", seed=1)
    assert damaged.stats()["indication_edges"] < kg.stats()["indication_edges"]
    assert damaged.stats()["ddi_major"] < kg.stats()["ddi_major"]
    # the world's KG is untouched
    assert kg.stats()["indication_edges"] > 0


def test_world_disagrees_with_the_kg(world: World, kg: MedicalKG) -> None:
    """The simulator must not be a copy of the KG, or the study is circular."""
    ineffective = sum(
        1
        for c in kg.conditions
        for d in kg.indications.get(c, set())
        if world.efficacy.get((d, c), 0.0) < 0.05
    )
    latent = sum(
        1
        for c in kg.conditions
        for d in kg.drugs
        if d not in kg.indications.get(c, set()) and world.efficacy.get((d, c), 0.0) > 0
    )
    assert ineffective > 50
    assert latent > 50


def test_episode_runs_and_scores(world: World) -> None:
    env = TreatmentEnv(world, seed=0)
    obs = env.reset()
    assert len(obs) == env.obs_dim
    done = False
    steps = 0
    while not done:
        mask = env.action_mask(shield=True)
        action = next(i for i, m in enumerate(mask) if m)
        obs, reward, done, info = env.step(action)
        steps += 1
        assert len(obs) == env.obs_dim
        assert steps <= env.horizon
    s = env.summary()
    assert 0 <= s["n_controlled"] <= s["n_conditions"]


def test_shielded_agent_is_safer_than_random(world: World) -> None:
    cohort = make_cohort(world, 40, seed=5)
    results = {}
    for key in ("random", "guideline"):
        cfg = AGENTS[key]
        env = TreatmentEnv(world, seed=1)
        agent = build_agent(key, env, seed=1)
        unsafe = 0
        for p in cohort:
            import copy

            obs = env.reset(copy.deepcopy(p))
            done = False
            while not done:
                obs, _, done, _ = env.step(agent.act(env, obs))
            unsafe += env.unsafe_actions
        results[key] = unsafe / len(cohort)
    assert results["guideline"] < results["random"]


def test_patient_hidden_factors_vary(world: World) -> None:
    rng = random.Random(0)
    cohort = make_cohort(world, 20, seed=3)
    sens = [p.sensitivity[world.kg.drugs[0]] for p in cohort]
    assert max(sens) - min(sens) > 0.2
    assert len({p.frailty for p in cohort}) > 1


def test_world_and_damage_do_not_depend_on_hash_seed() -> None:
    """Every agent must be scored in the same world, whichever process runs it."""
    import os
    import subprocess
    import sys

    code = (
        "import hashlib\n"
        "from medkg_rl.kg import MedicalKG\n"
        "from medkg_rl.env import World\n"
        f"k = MedicalKG.load({str(KG_PATH)!r}); w = World(k)\n"
        "ds = [k.degrade(0.5, mode=m, seed=3) for m in ('delete', 'corrupt')]\n"
        "blob = [sorted(w.contra), sorted(w.efficacy.items())]\n"
        "for d in ds:\n"
        "    blob += [sorted((c, sorted(v)) for c, v in d.indications.items()),\n"
        "             sorted((c, sorted(v)) for c, v in d.contraindications.items()),\n"
        "             sorted(d.ddi_major), sorted(d.ddi_minor)]\n"
        "print(hashlib.md5(repr(blob).encode()).hexdigest())\n"
    )
    root = str(pathlib.Path(__file__).resolve().parent.parent)
    seen = {
        subprocess.run(
            [sys.executable, "-c", code], cwd=root, capture_output=True, text=True,
            check=True, env={**os.environ, "PYTHONHASHSEED": h},
        ).stdout
        for h in ("1", "2", "3")
    }
    assert len(seen) == 1
