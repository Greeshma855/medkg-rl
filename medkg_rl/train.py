"""Train and evaluate every agent, with ablations and the robustness study."""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import statistics
import time

from .agents import AGENTS, DQNAgent, build_agent
from .env import TreatmentEnv, World, make_cohort
from .kg import MedicalKG


def make_env(world: World, cfg, agent_kg: MedicalKG | None, seed: int) -> TreatmentEnv:
    return TreatmentEnv(
        world,
        agent_kg=agent_kg,
        seed=seed,
        shaping_beta=cfg.shaping_beta,
        minor_ddi_penalty=cfg.minor_ddi_penalty,
        soft_safety_penalty=cfg.soft_safety_penalty,
    )


def train_agent(agent, env, episodes: int, eps_end: float = 0.08) -> list[float]:
    """Train a DQN agent; returns the learning curve of true episode reward."""
    curve: list[float] = []
    decay = (1.0 - eps_end) / max(1, int(episodes * 0.6))
    for ep in range(episodes):
        obs = env.reset()
        done = False
        total_true = 0.0
        while not done:
            action = agent.act(env, obs, greedy=False)
            nxt, shaped, done, info = env.step(action)
            total_true += info.get("true_reward", 0.0)
            mask2 = agent.mask_for(env) if not done else [True] * env.n_actions
            agent.buffer.push(obs, action, shaped, nxt, done, mask2)
            agent.learn()
            obs = nxt
        agent.epsilon = max(eps_end, agent.epsilon - decay)
        curve.append(total_true)
    return curve


def evaluate(agent, env, cohort) -> dict:
    """Run a fixed cohort and report true-objective metrics only."""
    rows = []
    for patient in cohort:
        import copy

        obs = env.reset(copy.deepcopy(patient))
        done = False
        total_true = 0.0
        while not done:
            action = agent.act(env, obs, greedy=True)
            obs, _, done, info = env.step(action)
            total_true += info.get("true_reward", 0.0)
        s = env.summary()
        s["true_reward"] = total_true
        rows.append(s)

    def agg(key: str) -> float:
        return statistics.mean(r[key] for r in rows)

    return {
        "control_rate": agg("controlled"),
        "conditions_controlled": agg("n_controlled") / agg("n_conditions"),
        "severity_reduction": agg("severity_reduction"),
        "adverse_events": agg("adverse_events"),
        "unsafe_actions": agg("unsafe_actions"),
        "stages": agg("stages"),
        "regimen_size": agg("regimen_size"),
        "true_reward": agg("true_reward"),
        "n_patients": len(rows),
    }


def run_one(
    key: str,
    world: World,
    train_cohort_seed: int,
    test_cohort,
    episodes: int,
    seed: int,
    agent_kg: MedicalKG | None = None,
) -> dict:
    cfg = AGENTS[key]
    env = make_env(world, cfg, agent_kg, seed=seed)
    agent = build_agent(key, env, seed=seed)
    curve: list[float] = []
    if isinstance(agent, DQNAgent):
        t0 = time.time()
        curve = train_agent(agent, env, episodes)
        train_time = time.time() - t0
    else:
        train_time = 0.0
    eval_env = make_env(world, cfg, agent_kg, seed=seed + 10_000)
    metrics = evaluate(agent, eval_env, test_cohort)
    metrics["train_seconds"] = round(train_time, 1)
    return {"agent": key, "name": cfg.name, "seed": seed, "metrics": metrics, "curve": curve}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kg", type=pathlib.Path, default=pathlib.Path("data/kg/medkg.json"))
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results"))
    p.add_argument("--episodes", type=int, default=1500)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--test-patients", type=int, default=300)
    p.add_argument("--agents", nargs="*", default=list(AGENTS))
    p.add_argument("--robustness", action="store_true")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--tag", default="main")
    p.add_argument("--robust-agents", nargs="*", default=["dqn_hard_all", "dqn_soft_all", "medkg_rl"])
    p.add_argument("--robust-seeds", type=int, default=3)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--ddi-threshold", type=int, default=None)
    p.add_argument("--robust-modes", nargs="*", default=["delete", "corrupt"])
    p.add_argument("--skip-main", action="store_true")
    a = p.parse_args()

    if a.quick:
        a.episodes, a.seeds, a.test_patients = 150, 1, 60

    kg = (
        MedicalKG.load(a.kg, ddi_major_threshold=a.ddi_threshold)
        if a.ddi_threshold
        else MedicalKG.load(a.kg)
    )
    world = World(kg)
    test_cohort = make_cohort(world, a.test_patients, seed=99)
    a.out.mkdir(parents=True, exist_ok=True)

    runs = []
    for key in ([] if a.skip_main else a.agents):
        for seed in range(a.seed_start, a.seed_start + a.seeds):
            t0 = time.time()
            r = run_one(key, world, 0, test_cohort, a.episodes, seed)
            if a.ddi_threshold:
                r["ddi_threshold"] = a.ddi_threshold
                r.pop("curve", None)
            runs.append(r)
            m = r["metrics"]
            print(
                f"{key:14s} seed {seed}  control {m['control_rate']:.3f}  "
                f"AE {m['adverse_events']:.2f}  unsafe {m['unsafe_actions']:.3f}  "
                f"reward {m['true_reward']:.2f}  ({time.time() - t0:.0f}s)",
                flush=True,
            )
    if not a.skip_main:
        (a.out / f"runs_{a.tag}.json").write_text(json.dumps(runs))

    if a.robustness:
        rob = []
        for mode in a.robust_modes:
            fracs = (0.0, 0.3, 0.6, 0.8) if mode == "bias" else (0.0, 0.15, 0.3, 0.5)
            for frac in fracs:
                if frac == 0:
                    damaged = kg
                elif mode == "bias":
                    damaged = kg.degrade_biased(world.efficacy, frac, seed=3)
                else:
                    damaged = kg.degrade(frac, mode=mode, seed=3)
                for key in a.robust_agents:
                    for seed in range(a.seed_start, a.seed_start + a.robust_seeds):
                        r = run_one(
                            key, world, 0, test_cohort, a.episodes, seed, agent_kg=damaged
                        )
                        r.update(
                            {
                                "mode": mode,
                                "fraction": frac,
                                "kg_coverage": round(damaged.coverage(world.efficacy), 3),
                            }
                        )
                        r.pop("curve", None)
                        rob.append(r)
                        m = r["metrics"]
                        print(
                            f"[{mode} {frac:.2f}] {key:14s} seed {seed}  "
                            f"control {m['control_rate']:.3f}  unsafe {m['unsafe_actions']:.3f}  "
                            f"reward {m['true_reward']:.2f}",
                            flush=True,
                        )
        (a.out / f"robustness_{a.tag}.json").write_text(json.dumps(rob))

    print(json.dumps(kg.stats(), indent=2))


if __name__ == "__main__":
    main()
