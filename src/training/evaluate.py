"""
Evaluation metrics and baseline comparison utilities.

Computes clinical glucose control metrics:
- TIR (Time in Range): 70-180 mg/dL
- TBR (Time Below Range): < 70 mg/dL
- TBR-severe: < 54 mg/dL
- TAR (Time Above Range): > 180 mg/dL
- CV (Coefficient of Variation)
- Mean Glucose
"""

from __future__ import annotations

import sys
import os
from dataclasses import dataclass
from collections import namedtuple
from typing import Callable

import numpy as np

# Add project root to path
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

_SIMGLUCOSE_ROOT = os.path.join(_PROJECT_ROOT, "simglucose")
if _SIMGLUCOSE_ROOT not in sys.path:
    sys.path.insert(0, _SIMGLUCOSE_ROOT)

from src.agent.mpc_baseline import MPCBaselineController


@dataclass
class EvalMetrics:
    """Clinical evaluation metrics for glucose control."""

    tir: float
    tbr: float
    tbr_severe: float
    tar: float
    mean_bg: float
    std_bg: float
    cv: float
    min_bg: float
    max_bg: float
    total_insulin: float
    n_hypo_events: int
    episode_reward: float

    def summary(self) -> str:
        return (
            f"=== Glucose Control Metrics ===\n"
            f"  TIR  (70-180):  {self.tir:.1%}\n"
            f"  TBR  (< 70):    {self.tbr:.1%}\n"
            f"  TBR  (< 54):    {self.tbr_severe:.1%}\n"
            f"  TAR  (> 180):   {self.tar:.1%}\n"
            f"  Mean BG:        {self.mean_bg:.1f} mg/dL\n"
            f"  Std BG:         {self.std_bg:.1f} mg/dL\n"
            f"  CV:             {self.cv:.1%}\n"
            f"  BG Range:       [{self.min_bg:.0f}, {self.max_bg:.0f}] mg/dL\n"
            f"  Total Insulin:  {self.total_insulin:.1f} U\n"
            f"  Hypo Events:    {self.n_hypo_events}\n"
            f"  Episode Reward: {self.episode_reward:.2f}\n"
        )

    def meets_targets(self, targets: dict) -> dict[str, bool]:
        return {
            "tir": self.tir >= targets.get("tir_min", 0.70),
            "tbr": self.tbr <= targets.get("tbr_max", 0.04),
            "tbr_severe": self.tbr_severe <= targets.get("tbr_severe_max", 0.01),
            "tar": self.tar <= targets.get("tar_max", 0.25),
            "cv": self.cv <= targets.get("cv_max", 0.36),
        }


def _format_action_for_env(env, basal: float, bolus: float = 0.0) -> np.ndarray:
    mode = getattr(env, "action_mode", "basal")
    if mode == "basal_bolus":
        return np.array([max(0.0, basal), max(0.0, bolus)], dtype=np.float32)
    return np.array([max(0.0, basal)], dtype=np.float32)


def compute_metrics(
    bg_trace: list[float],
    insulin_trace: list[float],
    total_reward: float = 0.0,
) -> EvalMetrics:
    bg = np.array(bg_trace, dtype=np.float64)
    n = len(bg)

    if n == 0:
        return EvalMetrics(
            tir=0.0,
            tbr=0.0,
            tbr_severe=0.0,
            tar=0.0,
            mean_bg=0.0,
            std_bg=0.0,
            cv=0.0,
            min_bg=0.0,
            max_bg=0.0,
            total_insulin=0.0,
            n_hypo_events=0,
            episode_reward=0.0,
        )

    tir = np.mean((bg >= 70) & (bg <= 180))
    tbr = np.mean(bg < 70)
    tbr_severe = np.mean(bg < 54)
    tar = np.mean(bg > 180)
    mean_bg = np.mean(bg)
    std_bg = np.std(bg)
    cv = std_bg / mean_bg if mean_bg > 0 else 0.0

    in_hypo = bg < 70
    n_hypo_events = 0
    for i in range(1, n):
        if in_hypo[i] and not in_hypo[i - 1]:
            n_hypo_events += 1

    total_insulin = sum(insulin_trace) if insulin_trace else 0.0

    return EvalMetrics(
        tir=float(tir),
        tbr=float(tbr),
        tbr_severe=float(tbr_severe),
        tar=float(tar),
        mean_bg=float(mean_bg),
        std_bg=float(std_bg),
        cv=float(cv),
        min_bg=float(np.min(bg)),
        max_bg=float(np.max(bg)),
        total_insulin=float(total_insulin),
        n_hypo_events=int(n_hypo_events),
        episode_reward=float(total_reward),
    )


def aggregate_metrics(metrics_list: list[EvalMetrics]) -> EvalMetrics:
    if not metrics_list:
        return compute_metrics([], [])

    def mean_attr(attr: str) -> float:
        return float(np.mean([getattr(m, attr) for m in metrics_list]))

    return EvalMetrics(
        tir=mean_attr("tir"),
        tbr=mean_attr("tbr"),
        tbr_severe=mean_attr("tbr_severe"),
        tar=mean_attr("tar"),
        mean_bg=mean_attr("mean_bg"),
        std_bg=mean_attr("std_bg"),
        cv=mean_attr("cv"),
        min_bg=mean_attr("min_bg"),
        max_bg=mean_attr("max_bg"),
        total_insulin=mean_attr("total_insulin"),
        n_hypo_events=int(round(mean_attr("n_hypo_events"))),
        episode_reward=mean_attr("episode_reward"),
    )


def evaluate_policy(
    model,
    env,
    n_episodes: int = 10,
    deterministic: bool = True,
    verbose: bool = True,
) -> list[EvalMetrics]:
    all_metrics: list[EvalMetrics] = []

    for ep in range(n_episodes):
        obs, info = env.reset()
        bg_trace = [info.get("bg", 120.0)]
        insulin_trace = []
        total_reward = 0.0
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)

            bg_trace.append(info.get("bg", 0.0))
            insulin_trace.append(info.get("insulin_delivered", 0.0))
            total_reward += reward
            done = terminated or truncated

        metrics = compute_metrics(bg_trace, insulin_trace, total_reward)
        all_metrics.append(metrics)
        if verbose:
            print(f"Episode {ep + 1}/{n_episodes}:")
            print(metrics.summary())

    if verbose and all_metrics:
        agg = aggregate_metrics(all_metrics)
        print("\n=== Aggregate Metrics ===")
        print(f"  Avg TIR: {agg.tir:.1%}")
        print(f"  Avg TBR: {agg.tbr:.1%}")
        print(f"  Avg TAR: {agg.tar:.1%}")
        print(f"  Avg Mean BG: {agg.mean_bg:.1f} mg/dL")

    return all_metrics


def evaluate_pid_baseline(env, n_episodes: int = 10, verbose: bool = True) -> list[EvalMetrics]:
    from simglucose.controller.pid_ctrller import PIDController

    pid = PIDController(P=0.001, I=0.00001, D=0.001, target=140)
    Observation = namedtuple("Observation", ["CGM"])
    all_metrics: list[EvalMetrics] = []

    for ep in range(n_episodes):
        _, info = env.reset()
        bg_trace = [info.get("bg", 120.0)]
        insulin_trace = []
        total_reward = 0.0
        done = False

        while not done:
            cgm_obs = Observation(CGM=info.get("cgm", 120.0))
            pid_action = pid.policy(
                cgm_obs,
                0,
                False,
                sample_time=env.unwrapped._sample_time if hasattr(env, "unwrapped") else 3,
            )
            action = _format_action_for_env(env, basal=pid_action.basal, bolus=pid_action.bolus)
            _, reward, terminated, truncated, info = env.step(action)

            bg_trace.append(info.get("bg", 0.0))
            insulin_trace.append(info.get("insulin_delivered", 0.0))
            total_reward += reward
            done = terminated or truncated

        pid.reset()
        metrics = compute_metrics(bg_trace, insulin_trace, total_reward)
        all_metrics.append(metrics)
        if verbose:
            print(f"PID Episode {ep + 1}/{n_episodes}:")
            print(metrics.summary())

    return all_metrics


def evaluate_mpc_baseline(
    env,
    n_episodes: int = 10,
    verbose: bool = True,
    target_bg: float = 120.0,
) -> list[EvalMetrics]:
    mpc = MPCBaselineController(
        target_bg=target_bg,
        max_bolus=getattr(env, "max_bolus", 10.0),
    )
    all_metrics: list[EvalMetrics] = []

    for ep in range(n_episodes):
        _, info = env.reset()
        bg_trace = [info.get("bg", 120.0)]
        insulin_trace = []
        total_reward = 0.0
        done = False

        while not done:
            cgm = float(info.get("cgm", 120.0))
            iob = float(info.get("iob", 0.0))
            basal, bolus = mpc.policy(
                cgm=cgm,
                iob=iob,
                max_basal=getattr(env, "max_basal", 5.0),
                max_bolus=getattr(env, "max_bolus", 10.0),
            )
            action = _format_action_for_env(env, basal=basal, bolus=bolus)
            _, reward, terminated, truncated, info = env.step(action)

            bg_trace.append(info.get("bg", 0.0))
            insulin_trace.append(info.get("insulin_delivered", 0.0))
            total_reward += reward
            done = terminated or truncated

        mpc.reset()
        metrics = compute_metrics(bg_trace, insulin_trace, total_reward)
        all_metrics.append(metrics)
        if verbose:
            print(f"MPC Episode {ep + 1}/{n_episodes}:")
            print(metrics.summary())

    return all_metrics


def compare_baselines(
    env_factory: Callable[[str], any],
    patient_names: list[str],
    model=None,
    n_episodes: int = 3,
    include_pid: bool = True,
    include_mpc: bool = True,
) -> list[dict]:
    """
    Evaluate RL/PID/MPC over a patient cohort.

    Returns:
        List of flat records for reporting and CSV export.
    """
    records = []
    for patient in patient_names:
        env = env_factory(patient)
        try:
            if model is not None:
                rl_metrics = aggregate_metrics(
                    evaluate_policy(model, env, n_episodes=n_episodes, verbose=False)
                )
                records.append(
                    {
                        "patient": patient,
                        "controller": "rl",
                        "tir": rl_metrics.tir,
                        "tbr": rl_metrics.tbr,
                        "tar": rl_metrics.tar,
                        "mean_bg": rl_metrics.mean_bg,
                        "cv": rl_metrics.cv,
                        "total_insulin": rl_metrics.total_insulin,
                    }
                )

            if include_pid:
                pid_metrics = aggregate_metrics(
                    evaluate_pid_baseline(env, n_episodes=n_episodes, verbose=False)
                )
                records.append(
                    {
                        "patient": patient,
                        "controller": "pid",
                        "tir": pid_metrics.tir,
                        "tbr": pid_metrics.tbr,
                        "tar": pid_metrics.tar,
                        "mean_bg": pid_metrics.mean_bg,
                        "cv": pid_metrics.cv,
                        "total_insulin": pid_metrics.total_insulin,
                    }
                )

            if include_mpc:
                mpc_metrics = aggregate_metrics(
                    evaluate_mpc_baseline(env, n_episodes=n_episodes, verbose=False)
                )
                records.append(
                    {
                        "patient": patient,
                        "controller": "mpc",
                        "tir": mpc_metrics.tir,
                        "tbr": mpc_metrics.tbr,
                        "tar": mpc_metrics.tar,
                        "mean_bg": mpc_metrics.mean_bg,
                        "cv": mpc_metrics.cv,
                        "total_insulin": mpc_metrics.total_insulin,
                    }
                )
        finally:
            if hasattr(env, "close"):
                env.close()

    return records
