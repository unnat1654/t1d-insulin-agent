<div align="center">

# 🩸 Insulin-Agent

### A Hybrid Closed-Loop Artificial Pancreas
**Soft Actor-Critic × Zone MPC × Extended Kalman Filter × Gemini LLM**

*An open implementation of the review paper*
*"Automated Insulin Injector and Lifestyle Enhancer: A Review of Deep Reinforcement Learning and AI-Based Systems for Diabetes Management"*

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Stable-Baselines3](https://img.shields.io/badge/SB3-2.1+-23a455)](https://github.com/DLR-RM/stable-baselines3)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Gemini](https://img.shields.io/badge/Gemini-1.5%20Flash-4285F4?logo=google&logoColor=white)](https://ai.google.dev/)
[![simglucose](https://img.shields.io/badge/simglucose-UVa%2FPadova-blueviolet)](https://github.com/jxx123/simglucose)

</div>

---

## ✨ Why this project exists

Type 1 Diabetes is a continuous control problem: a non-linear, time-varying, partially observable plant (the human body), driven by stochastic disturbances (meals, stress, sleep, exercise), with a one-sided cost asymmetry (hypoglycemia is much worse than hyperglycemia). Classical PID and even adaptive MPC controllers handle the textbook cases — they break on the long tail.

This repo turns the architecture proposed in our review paper into running code. It is **not** a single SAC policy hitting a CGM signal: it is a layered, physics-informed, safety-bounded hybrid controller that **shares the action space with a Zone MPC** and **shares the user channel with a Gemini-powered lifestyle agent**.

> The RL agent does not learn insulin delivery from scratch. It learns the **residual** — the correction the physics-based MPC didn't anticipate.

---

## 🧠 System Architecture

```
                              ┌──────────────────────────────────────┐
                              │   simglucose (UVa/Padova T1D Sim)    │
                              │   30 virtual patients · CGM · pump   │
                              └───────────────┬──────────────────────┘
                                              │ CGM, meals, exercise
                                              ▼
       ┌───────────────────────────────────────────────────────────────────────┐
       │                           RLInsulinEnv (Gymnasium)                    │
       │                                                                       │
       │  ┌────────────┐     ┌────────────┐    ┌──────────────┐                │
       │  │ EKF +      │ ─▶ │ Zone MPC   │ ─▶ │ FeatureEng   │                │
       │  │ Bergman    │     │ (SLSQP)    │    │ 28-dim obs   │                │
       │  └────────────┘     └─────┬──────┘    └──────┬───────┘                │
       │   SG, SI, ka            u_MPC                │                        │
       │                                              ▼                        │
       │                              ┌────────────────────────────┐           │
       │                              │  SAC Residual Policy (RL)  │           │
       │                              │  Δu ∈ [-1.5, +2.0] U/hr    │           │
       │                              └─────┬──────────────────────┘           │
       │                                    │ u = u_MPC + Δu                   │
       │                                    ▼                                  │
       │                              ┌──────────────┐                         │
       │                              │ SafetyLayer  │  (hard constraints)     │
       │                              └──────┬───────┘                         │
       │                                     │ filtered insulin                │
       │                              ┌──────▼───────┐    ┌─────────────────┐  │
       │                              │ Insulin Pump │    │ DisasterMemory  │  │
       │                              └──────────────┘    │ (per-patient)   │  │
       │                                                  └─────────────────┘  │
       └───────────────────────────────────────────────────────────────────────┘
                                              ▲
                                              │ MealContext / ExerciseContext
                                              │
       ┌──────────────────────────────────────┴───────────────────────────────┐
       │                  LLM Lifestyle Agent (Gemini 1.5 Flash)              │
       │  natural-language meal/exercise parsing · NutritionRAG · Safety      │
       │  daily meal-plan generator from 24-h glucose trends (TIR/TBR/CV)     │
       └──────────────────────────────────────────────────────────────────────┘
                                              ▲
                                              │ WebSocket
       ┌──────────────────────────────────────┴───────────────────────────────┐
       │              FastAPI server  ↔  React + Vite + Tailwind UI           │
       └──────────────────────────────────────────────────────────────────────┘
```

### The five training phases (each layer adds capability, not complexity)

| Phase | Innovation | Why it matters |
|-------|------------|----------------|
| **1** | **EKF + Bergman Minimal Model** in log-space | Replaces 95-dim CGM history with a 10-dim physiologically-grounded state. Estimates patient-specific `SG`, `SI`, `kₐ` online — implicit personalisation, no calibration. |
| **2** | **Zone MPC** (SLSQP, 24-step horizon) | Provides a safe nominal action `u_MPC`. Asymmetric zone cost — hypo penalty `w_low=4.0`, hyper `w_high=1.0`. |
| **3** | **Residual SAC** policy | RL learns `Δu` on top of MPC, not raw `u`. Smaller action space, safer exploration, faster convergence. Bounds: `[-1.5, +2.0] U/hr`. |
| **4** | **Disaster Memory** | Per-patient JSON store of hypo/hyper near-misses. 6 similarity features appended to obs (28-dim total) — the agent learns "this state fingerprint led to a crash last Tuesday." |
| **5** | **Population training + PER** | 30-patient round-robin with Prioritized Experience Replay. Generalises before per-patient fine-tuning. |

---

## 🤖 The RL Model — and why SAC

We use **Soft Actor-Critic** from `stable-baselines3` with an `MlpPolicy` of `[256, 256]` hidden units.

| | Choice | Rationale |
|--|--------|-----------|
| Algorithm | **SAC** | Off-policy → sample-efficient (insulin episodes are long & expensive). Maximum-entropy objective explores safely. Continuous action space matches U/hr. Auto-tuned `ent_coef`. |
| Action mode | **Residual basal** | RL adds `Δu` to MPC's `u_MPC`. Asymmetric bounds (`-1.5` vs `+2.0`) — over-doses are corrected harder than under-doses. |
| Reward | **Magni risk index** (asymmetric, log-space) − IOB-overage penalty − hard `−10` for `BG < 54` | Clinically validated. Minimum at ~112 mg/dL where hypo & hyper risk equalise. |
| Replay | **Prioritized Experience Replay** | Rare hypo events drive learning; uniform sampling drowns them out. |
| Buffer | 300 000 transitions | Empirical sweet spot for 48-h episodes at 5-min sample time. |
| Discount | γ = 0.99 | Long horizons matter — postprandial dynamics span hours. |
| LR / batch | 3e-4 / 256 | SB3 SAC defaults; stable across all 30 patients. |
| Target SAC entropy | `auto` | Lets the policy decide its own exploration temperature. |
| Total timesteps | 500 000 | Population phase; per-patient fine-tune at 50 000. |

### Observation vector (28 floats, all normalised)

```
[ EKF (10) ]  G_est, X_est, I_est, SG_est, SI_est, ka_est, pred_error, σ_G, σ_SI, σ_ka
[ COB (1) ]   carbs on board (exponential decay model, ka from EKF)
[ IOB (1) ]   Scheiner quadratic activity curve
[ MPC (1) ]   u_MPC proposal — RL sees what it's correcting
[ time (2) ]  sin/cos of hour-of-day (circadian)
[ meal (4) ]  CHO, GI, time-since-meal, announced flag
[ exer (3) ]  is_exercising, intensity, minutes_remaining
[ disas(6)]   max-sim-any, max-sim-hypo, max-sim-hyper, recent-flag, hypo-frac, mem-fullness
```

---

## 🔬 Implementation of our review paper

This codebase is the operational counterpart to **`review_paper.md`** in this repo:

> *Automated Insulin Injector and Lifestyle Enhancer: A Review of Deep Reinforcement Learning and AI-Based Systems for Diabetes Management*

The paper surveys hybrid closed-loop DRL and LLM-driven lifestyle systems and argues for an integrated architecture. Here is how each section maps:

| Paper Section | Code |
|---------------|------|
| §2.1 PID/MPC baseline | [`src/agent/mpc_baseline.py`](src/agent/mpc_baseline.py) — Zone MPC + Legacy linearised MPC |
| §2.2 SAC actor-critic | [`src/training/train.py`](src/training/train.py) — SB3 SAC with PER |
| §2.3 Feature engineering (CGM, IOB, ROC, temporal, user) | [`src/agent/feature_engineer.py`](src/agent/feature_engineer.py) |
| §2.4 Safety mechanisms | [`src/agent/safety_layer.py`](src/agent/safety_layer.py) — hypo suspend, IOB ceiling, rate limit |
| §2.5 UVa/Padova simulator | [`simglucose/`](simglucose/) — vendored fork of `jxx123/simglucose` |
| §3 Hybrid closed-loop architecture | [`src/app/orchestrator.py`](src/app/orchestrator.py) |
| §4 LLM lifestyle agent + RAG | [`src/llm/`](src/llm/) — Gemini client, NutritionRAG, safety filter, trend analyzer |

---

## 🧪 The simulator — UVa/Padova via simglucose

We build on **[simglucose](https://github.com/jxx123/simglucose)**, an open-source Python re-implementation of the FDA-accepted **UVa/Padova T1D simulator**. It ships with **30 in-silico subjects** — 10 adolescents, 10 adults, 10 children — each with calibrated subcutaneous glucose-insulin dynamics, meal absorption, and pump pharmacokinetics.

What we did with it:
- Wrapped `T1DSimEnv` into a Gymnasium environment ([`simglucose/simglucose/envs/rl_insulin_env.py`](simglucose/simglucose/envs/rl_insulin_env.py))
- Injected EKF / Zone MPC / Disaster Memory inside the env step
- Population training **shuffles** patients per episode (Phase 5) — the policy never sees the same order twice, so it can't learn patient-id heuristics
- Realistic Dexcom CGM noise (15 mg/dL std) baked into the EKF observation noise

Clinical evaluation targets (from `configs/training_config.yaml`):

```yaml
TIR (70-180)        > 70 %
TBR (< 70)          <  4 %
TBR severe (< 54)   <  1 %
TAR (> 180)         < 25 %
CV                  < 36 %
```

---

## 💡 Where we innovated — the LLM × RL handshake

The novel contribution beyond the paper's review scope is **how the LLM and RL share state without colliding**.

### `SharedContext` — the contract

Both loops read & write a single `SharedContext` object:

```python
class SharedContext:
    current_bg, bg_trend, iob
    planned_meal_cho, planned_meal_gi, planned_meal_time
    exercise_planned, exercise_type, exercise_intensity, exercise_duration_min
    time_in_range_24h, recent_hypo_events, recent_hyper_events
```

- **High-frequency RL loop** (every 5 min sim time / 1 s wall): reads context → injects meal/exercise features into the obs vector → writes back BG, IOB, trend.
- **Low-frequency LLM loop** (event-driven + 7 AM daily): user types "I'm having 60g pasta in 30 min" → Gemini parses to JSON → `LLMSafetyFilter` clamps values → context updated → RL sees an *announced* meal in the next obs and pre-bolusing emerges.

### Two-channel meal experience

The UI exposes **two distinct actions** that map cleanly to clinical reality:

1. **"Eat Now" button** — unannounced meal. Carbs hit the simulator scenario directly. The RL agent has to react from EKF prediction error alone. Tests robustness.
2. **Chat: "I'll eat 45g rice in 20 min"** — announced. LLM parses, sets context, RL sees the announcement two obs vectors before the carbs land. Tests the announcement-aware policy.

### LLM-as-coach, not LLM-as-controller

We deliberately **don't** let Gemini propose insulin doses. The LLM:
- Parses unstructured user text into structured `MealContext` / `ExerciseContext`
- Generates daily meal plans from 24-h trends (TIR/TBR/TAR/CV) — proactive, scheduled at 07:00
- Falls back deterministically when the API is down (regex parsing + hardcoded North-Indian meal template)

Anything dose-related goes through the safety layer. Hard line.

### Disaster memory as cross-episode learning

`DisasterMemory` records every hypo/hyper event with a 5-dim context fingerprint `[time_sin, time_cos, iob_norm, cob_norm, bg_trend]` and persists to JSON per-patient. At every step, the agent sees similarity scores to past disasters — turning episodic memory into observation features. The closest analog is **case-based reasoning grafted onto a deep RL policy.**

---

## 🛠️ Tech Stack

<table>
<tr><td><b>Layer</b></td><td><b>Stack</b></td></tr>
<tr><td>RL core</td><td>PyTorch · stable-baselines3 (SAC) · gymnasium · custom Prioritized Experience Replay</td></tr>
<tr><td>State estimation</td><td>NumPy · SciPy (SLSQP) · Bergman Minimal Model · Extended Kalman Filter</td></tr>
<tr><td>Simulator</td><td>simglucose (UVa/Padova T1D) — vendored fork</td></tr>
<tr><td>LLM</td><td>Google Gemini 1.5 Flash via REST · custom RAG · regex fallback parser</td></tr>
<tr><td>Backend</td><td>FastAPI · WebSockets · pydantic · python-dotenv · PyYAML</td></tr>
<tr><td>Frontend</td><td>React 19 · Vite · Tailwind CSS · Recharts · lucide-react · axios</td></tr>
<tr><td>Tooling</td><td>pytest · TensorBoard · mypy</td></tr>
</table>

---

## 📸 Dashboard

<p align="center">
  <img src="docs/dashboard.png" alt="Insulin-Agent dashboard" width="850"/>
</p>

The UI gives you:
- **Live BG trajectory** (40–300 mg/dL) and insulin overlay
- **Real-time stat cards** — current BG (color-coded), IOB, basal rate
- **Patient selector** across all 30 UVa/Padova subjects
- **Eat Now** for unannounced carb shocks
- **Get Meal Plan** for proactive Gemini-generated daily plans
- **Hybrid AI Assistant** chat — natural-language meal/exercise announcements

---

## 🚀 Setup

### Prerequisites
- Python 3.10+
- Node 18+ (for the dashboard)
- A Google AI Studio key for Gemini *(optional — the LLM falls back gracefully)*

### 1. Clone & install Python deps

```bash
git clone <this-repo> insulin-agent
cd insulin-agent
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set the Gemini key

```bash
echo "GEMINI_API_KEY=your_key_here" > .env
```

### 3. Train the policy *(or skip — checkpoints ship in `checkpoints/`)*

```bash
# Population training (30 patients, ~500k steps)
python -m src.training.train --config configs/training_config.yaml

# Quick sanity run
python -m src.training.train --total-timesteps 5000 --patient adolescent#001

# Per-patient fine-tune from a population checkpoint
python -m src.training.train \
    --fine-tune-from checkpoints/best/best_model.zip \
    --patient adult#003
```

TensorBoard logs land in `logs/tensorboard/`.

### 4. Run the FastAPI backend

```bash
uvicorn server:app --reload --host 0.0.0.0 --port 8000
```

### 5. Run the dashboard

```bash
cd ui
npm install
npm run dev          # http://localhost:5173
```

### 6. Test

```bash
pytest                                    # full suite
pytest tests/test_glucose_model.py        # EKF + Bergman
pytest tests/test_mpc_phase2.py           # Zone MPC
pytest tests/test_phase3.py               # residual policy integration
pytest tests/test_unannounced_scenarios.py
```

---

## 📁 Repo Layout

```
insulin-agent/
├── src/
│   ├── agent/              # EKF, Bergman, ZoneMPC, FeatureEngineer, Safety, DisasterMemory, Reward
│   ├── training/           # SAC train loop, PER buffer, evaluate, scenario generator
│   ├── llm/                # Gemini client, lifestyle agent, RAG, trend analyzer, safety filter
│   ├── app/                # Hybrid closed-loop orchestrator, user interface adapter
│   └── shared/             # SharedContext, dataclasses, enums, patient lists
├── simglucose/             # Vendored UVa/Padova simulator (extended w/ RLInsulinEnv)
├── configs/training_config.yaml
├── checkpoints/            # SAC weights + per-patient disaster memory JSONs
├── tests/                  # pytest — phase-by-phase coverage
├── ui/                     # React + Vite + Tailwind dashboard
├── server.py               # FastAPI + WebSocket bridge
├── review_paper.md         # The review paper this repo implements
└── requirements.txt
```

---

## 📊 Training Hyperparameters at a glance

```yaml
SAC:           lr=3e-4   batch=256   buffer=300k   γ=0.99   τ=0.005
Net arch:      [256, 256]            ent_coef=auto
Action:        residual_basal        Δu ∈ [-1.5, +2.0] U/hr
EKF noise:     CGM σ=15 mg/dL        process scale=1.0
Zone MPC:      horizon=24 (2 h)      zone=[80, 140]   w_low=4.0  w_high=1.0
Episode:       48 hours              sample=5 min
Patients:      30 (adolescent + adult + child × 10)
```

---

## 🎯 Clinical Targets

| Metric | Target | Why |
|--------|--------|-----|
| TIR (70–180 mg/dL) | > 70 % | International consensus |
| TBR < 70 | < 4 % | Hypo safety — primary constraint |
| TBR < 54 (severe) | < 1 % | Catastrophic; reward has hard −10 penalty |
| TAR > 180 | < 25 % | Long-term complication risk |
| CV | < 36 % | Variability — strongest predictor of hypo |

---

## 📜 References

The review paper (in `review_paper.md`) cites the foundational work this repo builds on — UVa/Padova simulator, SAC for glucose control, MPC artificial pancreas systems, LLMs for nutrition coaching, and the safety-augmented hybrid closed-loop literature.

---

## ⚠️ Disclaimer

Research artefact. **Not a medical device.** Trained and evaluated only against the in-silico UVa/Padova population. No clinical validation. Do not use for actual insulin delivery.

---

<div align="center">

*Built at the intersection of control theory, deep RL, and large language models.*

</div>
