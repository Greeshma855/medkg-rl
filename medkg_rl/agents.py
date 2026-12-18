"""Agents: non-learning baselines and masked DQN variants."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

NEG = -1e9


@dataclass
class AgentConfig:
    """One row of the comparison table."""

    name: str
    kind: str                       # 'random' | 'guideline' | 'dqn'
    hard_safety: bool = False       # tier 1+2 KG shield as an action mask
    hard_efficacy: bool = False     # KG indication edges as an action mask
    shaping_beta: float = 0.0       # soft efficacy prior
    minor_ddi_penalty: float = 0.0  # soft tier-3 risk
    soft_safety_penalty: float = 0.0
    prior_alpha: float = 0.0        # soft efficacy prior added to Q at selection
    prior_explore: bool = False     # bias exploration towards KG-indicated drugs


AGENTS: dict[str, AgentConfig] = {
    "random": AgentConfig("Random", "random"),
    "guideline": AgentConfig("Guideline rule", "guideline", hard_safety=True, hard_efficacy=True),
    "dqn_nokg": AgentConfig("DQN, no KG", "dqn"),
    "dqn_hard_all": AgentConfig(
        "DQN + hard mask on everything", "dqn", hard_safety=True, hard_efficacy=True
    ),
    "dqn_soft_all": AgentConfig(
        "DQN + soft KG only",
        "dqn",
        shaping_beta=1.0,
        minor_ddi_penalty=0.15,
        soft_safety_penalty=2.0,
        prior_alpha=1.5,
        prior_explore=True,
    ),
    "medkg_rl": AgentConfig(
        "MedKG-RL (hard safety + soft efficacy)",
        "dqn",
        hard_safety=True,
        shaping_beta=1.0,
        minor_ddi_penalty=0.15,
        prior_alpha=1.5,
        prior_explore=True,
    ),
    "medkg_rl_no_prior": AgentConfig(
        "ablation: hard safety, no soft prior", "dqn", hard_safety=True
    ),
    "medkg_rl_no_shield": AgentConfig(
        "ablation: soft prior, no safety shield",
        "dqn",
        shaping_beta=1.0,
        minor_ddi_penalty=0.15,
        prior_alpha=1.5,
        prior_explore=True,
    ),
}


# --------------------------------------------------------------------------
# non-learning baselines
# --------------------------------------------------------------------------


class RandomAgent:
    def __init__(self, cfg: AgentConfig, seed: int = 0) -> None:
        self.cfg = cfg
        self.rng = random.Random(seed)

    def act(self, env, obs, greedy: bool = True) -> int:
        mask = env.action_mask(shield=False)
        choices = [i for i, m in enumerate(mask) if m]
        return self.rng.choice(choices)


class GuidelineAgent:
    """A static, KG-driven rule: the indicated, non-contraindicated drug with
    the fewest documented side effects. No learning, no use of the response."""

    def __init__(self, cfg: AgentConfig, seed: int = 0) -> None:
        self.cfg = cfg

    def act(self, env, obs, greedy: bool = True) -> int:
        allowed = env.kg.allowed_actions(env.patient.conditions, env.regimen)
        tried = set(env.regimen) | set(env.failed)
        allowed = [d for d in allowed if d not in tried]
        if not allowed:
            allowed = [d for d in env.drugs if d not in tried]
        best = max(
            allowed,
            key=lambda d: (
                env.kg.efficacy_prior(d, env.patient.conditions),
                -len(env.kg.side_effects.get(d, [])),
            ),
        )
        return env.drug_index_of(best)


# --------------------------------------------------------------------------
# DQN
# --------------------------------------------------------------------------


class QNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.value = nn.Linear(hidden, 1)
        self.advantage = nn.Linear(hidden, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(x)
        a = self.advantage(h)
        return self.value(h) + a - a.mean(dim=-1, keepdim=True)


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, n_actions: int) -> None:
        self.buf: deque = deque(maxlen=capacity)
        self.obs_dim = obs_dim
        self.n_actions = n_actions

    def push(self, s, a, r, s2, done, mask2) -> None:
        self.buf.append((s, a, r, s2, done, mask2))

    def sample(self, batch: int, rng: random.Random):
        items = rng.sample(self.buf, batch)
        s = torch.tensor(np.array([i[0] for i in items]), dtype=torch.float32)
        a = torch.tensor([i[1] for i in items], dtype=torch.int64)
        r = torch.tensor([i[2] for i in items], dtype=torch.float32)
        s2 = torch.tensor(np.array([i[3] for i in items]), dtype=torch.float32)
        d = torch.tensor([float(i[4]) for i in items], dtype=torch.float32)
        m2 = torch.tensor(np.array([i[5] for i in items]), dtype=torch.bool)
        return s, a, r, s2, d, m2

    def __len__(self) -> int:
        return len(self.buf)


class DQNAgent:
    def __init__(
        self,
        cfg: AgentConfig,
        obs_dim: int,
        n_actions: int,
        seed: int = 0,
        lr: float = 7e-4,
        gamma: float = 0.95,
        hidden: int = 256,
        train_every: int = 2,
    ) -> None:
        self.train_every = train_every
        self.env_steps = 0
        self.cfg = cfg
        self.n_actions = n_actions
        self.gamma = gamma
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.q = QNet(obs_dim, n_actions, hidden)
        self.target = QNet(obs_dim, n_actions, hidden)
        self.target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buffer = ReplayBuffer(60_000, obs_dim, n_actions)
        self.epsilon = 1.0
        self.steps = 0

    # ---- masking ----

    def mask_for(self, env) -> list[bool]:
        if self.cfg.hard_safety and self.cfg.hard_efficacy:
            return env.action_mask(shield=True)
        if self.cfg.hard_safety:
            # safety shield applied over the full drug list, not only the KG's
            # indicated candidates: efficacy stays a soft signal.
            tried = set(env.regimen) | set(env.failed)
            mask = env.kg.safety_mask(env.patient.conditions, env.regimen, tried)
            if not any(mask):
                mask = [d not in tried for d in env.drugs]
            return mask
        if self.cfg.hard_efficacy:
            return env.kg_candidate_mask()
        return env.action_mask(shield=False)

    def act(self, env, obs, greedy: bool = False) -> int:
        mask = self.mask_for(env)
        prior = (
            env.kg.prior_vector(env.patient.conditions)
            if (self.cfg.prior_alpha or self.cfg.prior_explore)
            else None
        )
        if (not greedy) and self.rng.random() < self.epsilon:
            choices = [i for i, m in enumerate(mask) if m]
            if self.cfg.prior_explore and prior is not None:
                weights = [0.05 + prior[i] for i in choices]
                return self.rng.choices(choices, weights=weights, k=1)[0]
            return self.rng.choice(choices)
        with torch.no_grad():
            q = self.q(torch.tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0)
        if self.cfg.prior_alpha and prior is not None:
            q = q + self.cfg.prior_alpha * torch.tensor(prior, dtype=torch.float32)
        q[~torch.tensor(mask, dtype=torch.bool)] = NEG
        return int(torch.argmax(q).item())

    def learn(self, batch: int = 64) -> float | None:
        self.env_steps += 1
        if len(self.buffer) < 2_000 or self.env_steps % self.train_every:
            return None
        s, a, r, s2, d, m2 = self.buffer.sample(batch, self.rng)
        q = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next_online = self.q(s2)
            q_next_online[~m2] = NEG
            best = q_next_online.argmax(dim=1, keepdim=True)
            q_next = self.target(s2).gather(1, best).squeeze(1)
            target = r + self.gamma * (1 - d) * q_next
        loss = nn.functional.smooth_l1_loss(q, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        self.steps += 1
        if self.steps % 400 == 0:
            self.target.load_state_dict(self.q.state_dict())
        return float(loss.item())


def build_agent(key: str, env, seed: int = 0):
    cfg = AGENTS[key]
    if cfg.kind == "random":
        return RandomAgent(cfg, seed)
    if cfg.kind == "guideline":
        return GuidelineAgent(cfg, seed)
    return DQNAgent(cfg, env.obs_dim, env.n_actions, seed=seed)
