# MedKG-RL

**Knowledge-graph-constrained reinforcement learning for explainable, multi-stage treatment pathways in multi-morbid patients.**

MedKG-RL chooses a *sequence* of treatments for a patient with several chronic
conditions. Every choice is filtered and explained by a biomedical knowledge
graph (PrimeKG), and the policy is learned from the patient's response at each
stage.

The central design claim is **asymmetric knowledge injection**: a knowledge
graph's safety edges and its efficacy edges are not equally reliable, so they
should not enter the agent the same way.

| KG knowledge | Reliability | How MedKG-RL uses it |
| --- | --- | --- |
| disease–drug contraindication | high | **hard** action mask |
| major drug–drug interaction | high | **hard** action mask |
| minor drug–drug interaction | medium | reward penalty |
| drug–disease indication | incomplete | reward shaping + action prior |

Blocking on incomplete efficacy edges makes the agent brittle; nudging with
them keeps the benefit without the brittleness. The robustness study measures
exactly this by damaging the agent's knowledge graph while the simulated world
keeps the truth.

---

## Quick start

```bash
python -m venv venv && . venv/bin/activate
pip install -r requirements.txt

# 1. get PrimeKG (about 1 GB)
mkdir -p data/primekg
curl -L -o data/primekg/kg.csv https://dataverse.harvard.edu/api/access/datafile/6180620

# 2. build the clinical subgraph used by the agent and the app
python -m medkg_rl.build_kg --primekg data/primekg/kg.csv --out data/kg

# 3. reproduce the experiments (CPU only)
python -m medkg_rl.run_all --workers 4        # about 40 minutes on 4 cores
python -m medkg_rl.analyze
python -m medkg_rl.stats
python -m medkg_rl.make_tables
python -m medkg_rl.figures

# 4. train a policy and run the web application
python -m medkg_rl.train_policy --episodes 4000
uvicorn medkg_rl.serve:app --reload      # then open http://127.0.0.1:8000
```

No GPU is required. One agent/seed takes two to six minutes on a laptop CPU.

---

## What is in the repository

| Path | Contents |
| --- | --- |
| `medkg_rl/build_kg.py` | Extracts the clinical subgraph from PrimeKG |
| `medkg_rl/kg.py` | KG layer: candidate retrieval, safety tiers, explanations, edge damage |
| `medkg_rl/env.py` | MedKG-Sim: the multi-stage treatment environment and the ground-truth world |
| `medkg_rl/agents.py` | Baselines and masked/duelling DQN variants |
| `medkg_rl/train.py` | Training, evaluation, and the robustness sweep |
| `medkg_rl/analyze.py` | Aggregates runs into the paper's tables |
| `medkg_rl/figures.py` | Figures |
| `medkg_rl/serve.py` | FastAPI backend |
| `web/` | Clinician-facing interface (no build step) |
| `paper/` | LaTeX source of the paper |
| `tests/` | Checks on the KG tiers, the environment and the simulator's independence |

## The environment (MedKG-Sim)

* 12 chronic conditions, 462 drugs drawn from PrimeKG indication edges.
* Each patient has 2–4 conditions, each with a severity, plus a **hidden**
  per-drug sensitivity and frailty the agent cannot observe.
* Up to 8 stages. At each stage the agent prescribes one untried drug; the
  simulated patient responds; a drug with no measurable response is
  discontinued.
* Reward = severity reduction − adverse events − unsafe prescriptions −
  polypharmacy − the cost of leaving disease uncontrolled, with a bonus when
  every condition falls below the control threshold.

The simulated world is deliberately **not** a copy of the knowledge graph:
20% of KG indication edges are clinically ineffective in the world, some
effective drug–condition pairs are absent from the KG, and 10% of KG
contraindications are not genuine while some true ones are missing. Without
this gap, any experiment on KG usefulness would be circular; `tests/` asserts
that the gap exists.

## Agents compared

| Key | Agent | Hard safety | Hard efficacy | Soft efficacy | Learns |
| --- | --- | --- | --- | --- | --- |
| `random` | Random | – | – | – | – |
| `guideline` | Guideline-style rule | ✓ | ✓ | ✓ | – |
| `dqn_nokg` | DQN without the KG | – | – | – | ✓ |
| `dqn_hard_all` | DQN, everything hard-masked | ✓ | ✓ | – | ✓ |
| `dqn_soft_all` | DQN, everything soft | – | – | ✓ | ✓ |
| `medkg_rl_no_prior` | ablation: shield only | ✓ | – | – | ✓ |
| `medkg_rl_no_shield` | ablation: prior only | – | – | ✓ | ✓ |
| `medkg_rl` | **MedKG-RL** | ✓ | – | ✓ | ✓ |

## Limitations

Patients are simulated. The results say which way of using a knowledge graph
is more robust, not that any particular drug sequence is clinically correct.
PrimeKG carries no interaction severity, so major interactions are identified
by a transparent proxy (shared side-effect count ≥ 30) that the paper reports a
sensitivity analysis for. The system is a research prototype and is not a
medical device.

## Data

[PrimeKG](https://doi.org/10.7910/DVN/IXA7BM) — Chandak, Huang and Zitnik,
*Building a knowledge graph to enable precision medicine*, Scientific Data 10,
67 (2023). Released under CC0. This repository does not redistribute it; the
quick start downloads it.

## Results summary

On 300 held-out simulated patients (5 seeds, 2,000 training episodes each):

| Agent | Patients controlled | Unsafe prescriptions |
| --- | --- | --- |
| Random | 0.021 | 2.003 |
| Guideline rule | 0.307 | 0.517 |
| DQN, no KG | 0.469 | 0.107 |
| DQN, all-hard KG | **0.669** | 0.022 |
| DQN, all-soft KG | 0.583 | 0.067 |
| **MedKG-RL** | 0.630 | **0.021** |

When the most effective 80% of therapies are missing from the graph (5 seeds,
1,200 episodes, 200 patients):

| Agent | Patients controlled | Unsafe prescriptions |
| --- | --- | --- |
| DQN, no KG (unaffected) | **0.405** | 0.144 |
| DQN, all-hard KG | 0.019 | 0.036 |
| DQN, all-soft KG | 0.300 | 0.121 |
| **MedKG-RL** | 0.341 | **0.029** |

Random deletion does not hurt hard masking, and MedKG-RL has no advantage there.
Random damage to the safety edges makes the shield less effective. See
`paper/medkg_rl.pdf`; `paper/anonymous.tex` builds the version for blind review.
