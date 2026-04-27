"""
Tests for reward.py — Phase 3 formulation (Magni risk index primary).
"""

import pytest
from src.agent.reward import reward_fn, risk_based_reward


def test_reward_is_highest_near_target_in_range():
    """Magni minimum near 112 mg/dL; 120 should beat 170."""
    reward_at_target = reward_fn(
        bg=120.0, insulin_dose=1.0, prev_bg=120.0, iob=0.0, prev_insulin=1.0
    )
    reward_off_target = reward_fn(
        bg=170.0, insulin_dose=1.0, prev_bg=170.0, iob=0.0, prev_insulin=1.0
    )
    assert reward_at_target > reward_off_target


def test_severe_hypoglycemia_penalty_is_stronger_than_severe_hyperglycemia():
    """bg=50 (< 54 catastrophic) must score lower than bg=320."""
    severe_hypo = reward_fn(
        bg=50.0, insulin_dose=1.0, prev_bg=50.0, iob=0.0, prev_insulin=1.0
    )
    severe_hyper = reward_fn(
        bg=320.0, insulin_dose=1.0, prev_bg=320.0, iob=0.0, prev_insulin=1.0
    )
    assert severe_hypo < severe_hyper


def test_smoothness_no_longer_affects_reward():
    """Phase 3: smoothness handled by MPC.  smoothness_weight is ignored."""
    stable = reward_fn(
        bg=120.0, insulin_dose=1.0, prev_bg=120.0,
        iob=0.0, prev_insulin=1.0, smoothness_weight=0.5,
    )
    jump = reward_fn(
        bg=120.0, insulin_dose=5.0, prev_bg=120.0,
        iob=0.0, prev_insulin=1.0, smoothness_weight=0.5,
    )
    assert stable == pytest.approx(jump, abs=1e-9)


def test_iob_penalty_weight_is_0_2():
    """IOB penalty = 0.2 × (iob − threshold) for iob > threshold."""
    reward_low_iob = reward_fn(
        bg=120.0, insulin_dose=1.0, prev_bg=120.0,
        iob=8.0, prev_insulin=1.0, iob_threshold=10.0,
    )
    reward_high_iob = reward_fn(
        bg=120.0, insulin_dose=1.0, prev_bg=120.0,
        iob=13.0, prev_insulin=1.0, iob_threshold=10.0,
    )
    # 0.2 * (13 - 10) = 0.6
    assert reward_low_iob - reward_high_iob == pytest.approx(0.6, rel=1e-5)


def test_iob_below_threshold_no_penalty():
    reward = reward_fn(
        bg=120.0, insulin_dose=1.0, prev_bg=120.0,
        iob=5.0, prev_insulin=1.0, iob_threshold=10.0,
    )
    reward_zero_iob = reward_fn(
        bg=120.0, insulin_dose=1.0, prev_bg=120.0,
        iob=0.0, prev_insulin=1.0, iob_threshold=10.0,
    )
    assert reward == pytest.approx(reward_zero_iob, abs=1e-9)


def test_catastrophic_hypo_applies_extra_penalty():
    """bg < 54 adds -10.0 on top of Magni risk."""
    just_above = reward_fn(
        bg=55.0, insulin_dose=1.0, prev_bg=55.0, iob=0.0, prev_insulin=1.0
    )
    just_below = reward_fn(
        bg=53.0, insulin_dose=1.0, prev_bg=53.0, iob=0.0, prev_insulin=1.0
    )
    # Difference must be at least 10 (catastrophic penalty) plus risk difference
    assert just_above - just_below > 9.5


def test_risk_based_reward_prefers_euglycemia():
    near_optimal = risk_based_reward(112.0)
    hypo = risk_based_reward(50.0)
    hyper = risk_based_reward(300.0)
    assert near_optimal > hypo
    assert near_optimal > hyper


def test_risk_based_reward_returns_nonpositive():
    """Magni risk is always ≥ 0, so negated reward ≤ 0."""
    for bg in [40.0, 70.0, 112.0, 180.0, 350.0]:
        assert risk_based_reward(bg) <= 0.0
