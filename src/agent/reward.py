"""
Composite reward function for glucose control — Phase 3.

Primary signal: Magni risk index (clinically validated, asymmetric, minimum
at ~112 mg/dL where hypo risk equals hyper risk at that glucose level).

Smoothness is no longer penalised here — the Zone MPC handles smoothness at
the nominal-controller layer.  Penalising it in the RL reward would create
conflicting objectives between the MPC and the residual corrector.

Reference:
    Magni et al., "A Model Predictive Control Approach to the Problem of
    Insulin Dosing in Subjects with Type 1 Diabetes", J. Process Control, 2007.
"""

import numpy as np


def reward_fn(
    bg: float,
    insulin_dose: float,
    prev_bg: float,
    iob: float,
    prev_insulin: float = 0.0,
    target: float = 120.0,
    iob_threshold: float = 10.0,
    smoothness_weight: float = 0.0,   # kept for call-site compat; not applied
) -> float:
    """
    Compute the composite reward for a single RL step.

    Phase 3 formulation:
        reward  =  risk_based_reward(bg)                  # Magni risk index
                −  0.2 · max(0, IOB − iob_threshold)      # IOB safety
                −  10.0 · 𝟙[bg < 54]                      # catastrophic hypo

    Args:
        bg:               Current blood glucose (mg/dL).
        insulin_dose:     Current insulin dose (U/hr) — retained for signature
                          compat; not used in Phase 3 reward computation.
        prev_bg:          Previous blood glucose (mg/dL) — retained for compat.
        iob:              Current insulin on board (U).
        prev_insulin:     Previous insulin dose — retained for compat.
        target:           Target glucose (mg/dL) — retained for compat.
        iob_threshold:    IOB safety threshold (U).
        smoothness_weight: Deprecated; ignored. MPC layer handles smoothness.

    Returns:
        Scalar reward value (higher = better).
    """
    # Primary: Magni risk index (asymmetric, clinically validated)
    reward = risk_based_reward(bg)

    # Secondary: IOB safety penalty (linear above threshold)
    if iob > iob_threshold:
        reward -= 0.2 * (iob - iob_threshold)

    # Catastrophic hypoglycemia — hard additional penalty
    if bg < 54.0:
        reward -= 10.0

    return reward


def risk_based_reward(bg: float) -> float:
    """
    Reward derived from the Magni risk index.

    The risk function is symmetric in log-space:
        f(BG) = 1.509 · (ln(BG)^1.084 − 5.381)
        risk  = 10 · f(BG)²

    Properties:
    - Minimum risk at ~112 mg/dL
    - Exponentially increasing risk for both hypo and hyper
    - Hypo weighted more than hyper (asymmetric log scaling)

    Returns:
        Negative risk scaled to roughly [−1, 0] for well-controlled glucose.
    """
    MIN_BG = 20.0
    MAX_BG = 600.0

    bg = max(MIN_BG, min(bg, MAX_BG))
    f_bg = 1.509 * (np.log(bg) ** 1.084 - 5.381)
    risk = 10.0 * f_bg ** 2

    return -risk / 100.0
