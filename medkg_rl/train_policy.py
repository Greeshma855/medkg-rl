"""Train a single MedKG-RL policy and save it for the web application."""

from __future__ import annotations

import argparse
import pathlib

import torch

from .agents import AGENTS, build_agent
from .env import World, make_cohort
from .kg import MedicalKG
from .train import evaluate, make_env, train_agent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kg", type=pathlib.Path, default=pathlib.Path("data/kg/medkg.json"))
    p.add_argument("--agent", default="medkg_rl")
    p.add_argument("--episodes", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/policy.pt"))
    a = p.parse_args()

    kg = MedicalKG.load(a.kg)
    world = World(kg)
    cfg = AGENTS[a.agent]
    env = make_env(world, cfg, None, seed=a.seed)
    agent = build_agent(a.agent, env, seed=a.seed)
    curve = train_agent(agent, env, a.episodes)
    test = make_cohort(world, 300, seed=99)
    metrics = evaluate(agent, make_env(world, cfg, None, seed=a.seed + 10_000), test)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": agent.q.state_dict(),
            "obs_dim": env.obs_dim,
            "n_actions": env.n_actions,
            "agent": a.agent,
            "episodes": a.episodes,
            "metrics": metrics,
            "curve": curve[-200:],
        },
        a.out,
    )
    print({k: round(v, 4) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
