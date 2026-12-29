"""Run every experiment in the paper on all CPU cores.

    python -m medkg_rl.run_all --workers 4

Main comparison: 8 agents, 5 seeds, 2,000 episodes, 300 test patients.
Robustness and threshold studies: 5 seeds, 1,200 episodes, 200 test patients.
The undamaged graph is the same condition for every kind of damage, so it is
trained once and shared. Finished jobs are logged and skipped on a restart.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pathlib
from collections import defaultdict

from .agents import AGENTS
from .env import World, make_cohort
from .kg import MedicalKG
from .train import run_one

ROBUST = ["dqn_hard_all", "dqn_soft_all", "medkg_rl"]
SEEDS = range(5)
LEVELS = {"delete": (0.15, 0.3, 0.5), "corrupt": (0.15, 0.3, 0.5), "bias": (0.3, 0.6, 0.8)}


def init() -> None:
    import torch

    torch.set_num_threads(1)


def jobs() -> list[tuple]:
    out = [("main", None, 0.0, a, s) for a in AGENTS for s in SEEDS]
    out += [("rob", "clean", 0.0, a, s) for a in ROBUST + ["dqn_nokg"] for s in SEEDS]
    for mode, levels in LEVELS.items():
        out += [("rob", mode, f, a, s) for f in levels for a in ROBUST for s in SEEDS]
    out += [("tau", None, t, a, s) for t in (15, 50) for a in ["dqn_nokg", *ROBUST] for s in SEEDS]
    return out


def run(job: tuple) -> tuple[tuple, dict]:
    kind, mode, x, key, seed = job
    kg = MedicalKG.load(ddi_major_threshold=x) if kind == "tau" else MedicalKG.load()
    world = World(kg)
    agent_kg = None
    if kind == "rob" and mode == "bias":
        agent_kg = kg.degrade_biased(world.efficacy, x, seed=3)
    elif kind == "rob" and mode != "clean":
        agent_kg = kg.degrade(x, mode=mode, seed=3)
    n, episodes = (300, 2000) if kind == "main" else (200, 1200)
    r = run_one(key, world, 0, make_cohort(world, n, seed=99), episodes, seed, agent_kg=agent_kg)
    if kind != "main":
        r.pop("curve")
    if kind == "rob":
        r.update(mode=mode, fraction=x, kg_coverage=(agent_kg or kg).coverage(world.efficacy))
    if kind == "tau":
        r["ddi_threshold"] = x
    return job, r


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results"))
    p.add_argument("--log", type=pathlib.Path, default=pathlib.Path("logs/run_all.jsonl"))
    a = p.parse_args()
    a.log.parent.mkdir(parents=True, exist_ok=True)

    done = {}
    if a.log.exists():
        for line in a.log.read_text().splitlines():
            j, r = json.loads(line)
            done[tuple(j)] = r
    todo = [j for j in jobs() if j not in done]
    with mp.get_context("spawn").Pool(a.workers, initializer=init) as pool, a.log.open("a") as fh:
        for i, (j, r) in enumerate(pool.imap_unordered(run, todo), 1):
            done[tuple(j)] = r
            fh.write(json.dumps([j, r]) + "\n")
            fh.flush()
            print(i, len(todo), j, round(r["metrics"]["control_rate"], 3), flush=True)

    files = defaultdict(list)
    for j in jobs():
        kind, _, x, key, _ = j
        name = {"main": f"runs_{key}", "rob": f"robustness_{key}", "tau": f"runs_tau{x}"}[kind]
        files[name].append(done[j])
    for name, rows in files.items():
        (a.out / f"{name}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
