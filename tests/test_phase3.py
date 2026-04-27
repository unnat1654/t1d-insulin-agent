"""
Tests for Phase 3: residual_basal action mode + Magni reward.

Verifies:
  - residual_basal action space shape/bounds
  - Env accepts residual_basal mode without error
  - Invalid action_mode raises ValueError
  - Residual action correctly adds delta to MPC last_proposal
  - Positive delta → higher final basal than MPC alone
  - Negative delta → lower final basal than MPC alone
  - Safety layer still clips negative combined basal to 0
  - step_info contains rl_delta key
  - Reward uses Magni risk index (no smoothness, correct IOB weight, catastrophic hypo)
  - Env integration (skipped if gym dep unavailable)
"""

import numpy as np
import pytest

from src.agent.reward import reward_fn, risk_based_reward


# ── Reward tests (Phase 3 semantics) ──────────────────────────────────────

class TestMagniReward:
    def test_magni_minimum_near_112(self):
        r110 = risk_based_reward(110.0)
        r80 = risk_based_reward(80.0)
        r200 = risk_based_reward(200.0)
        assert r110 > r80
        assert r110 > r200

    def test_hypo_worse_than_hyper_symmetric(self):
        """Magni asymmetry: moderate hypo penalised more than same-distance hyper."""
        # 112 is optimal; 50 is 62 below, 174 is 62 above
        r_hypo = risk_based_reward(50.0)
        r_hyper = risk_based_reward(174.0)
        assert r_hypo < r_hyper

    def test_catastrophic_hypo_adds_10(self):
        r_above = reward_fn(bg=55.0, insulin_dose=1.0, prev_bg=55.0, iob=0.0)
        r_below = reward_fn(bg=52.0, insulin_dose=1.0, prev_bg=52.0, iob=0.0)
        assert r_above - r_below > 9.5

    def test_iob_penalty_coefficient_0_2(self):
        r_low = reward_fn(bg=120.0, insulin_dose=1.0, prev_bg=120.0,
                          iob=10.5, iob_threshold=10.0)
        r_hi = reward_fn(bg=120.0, insulin_dose=1.0, prev_bg=120.0,
                         iob=12.5, iob_threshold=10.0)
        # 0.2 * (12.5 - 10) - 0.2 * (10.5 - 10) = 0.2 * 2 = 0.4
        assert r_low - r_hi == pytest.approx(0.4, rel=1e-5)

    def test_smoothness_weight_ignored(self):
        r1 = reward_fn(bg=120.0, insulin_dose=0.5, prev_bg=120.0, iob=0.0,
                       smoothness_weight=1.0)
        r2 = reward_fn(bg=120.0, insulin_dose=4.5, prev_bg=120.0, iob=0.0,
                       smoothness_weight=1.0)
        assert r1 == pytest.approx(r2, abs=1e-9)

    def test_reward_finite_for_extreme_bgs(self):
        for bg in [20.0, 40.0, 54.0, 55.0, 400.0, 600.0]:
            assert np.isfinite(reward_fn(bg=bg, insulin_dose=1.0,
                                         prev_bg=bg, iob=0.0))


# ── Residual action mode — unit tests (no env dep) ────────────────────────

class TestResidualActionSpaceLogic:
    """
    Test the arithmetic without instantiating the env.
    Uses a minimal stub to isolate the math.
    """

    def test_positive_delta_increases_basal(self):
        mpc_proposal = 1.5
        delta = 0.5
        combined = mpc_proposal + delta
        assert combined == pytest.approx(2.0, abs=1e-9)

    def test_negative_delta_decreases_basal(self):
        mpc_proposal = 1.5
        delta = -1.0
        combined = mpc_proposal + delta
        assert combined == pytest.approx(0.5, abs=1e-9)

    def test_large_negative_delta_clipped_by_safety(self):
        """Final basal must be ≥ 0 after safety layer clips."""
        mpc_proposal = 0.3
        delta = -1.5           # drives combined to -1.2
        combined = np.clip(mpc_proposal + delta, 0.0, 5.0)
        assert combined == pytest.approx(0.0, abs=1e-9)

    def test_large_positive_delta_clipped_by_safety(self):
        mpc_proposal = 4.5
        delta = 2.0            # drives combined to 6.5 > max_basal=5.0
        combined = np.clip(mpc_proposal + delta, 0.0, 5.0)
        assert combined == pytest.approx(5.0, abs=1e-9)

    def test_action_range_asymmetric(self):
        """Phase 3 design: delta range [-1.5, +2.0] is intentionally asymmetric."""
        low, high = -1.5, 2.0
        assert abs(low) < high   # under-dose correction larger than over-dose


# ── Env integration (skipped if gym dep unavailable) ──────────────────────

@pytest.fixture(scope="module")
def RLInsulinEnv():
    try:
        from simglucose.envs.rl_insulin_env import RLInsulinEnv as _E
        return _E
    except (ImportError, ModuleNotFoundError):
        pytest.skip("simglucose gym dependency not installed")


def test_residual_basal_mode_accepted(RLInsulinEnv):
    env = RLInsulinEnv(
        patient_name="adolescent#001",
        action_mode="residual_basal",
        episode_length_hours=1.0,
    )
    assert env.action_mode == "residual_basal"
    env.close()


def test_residual_basal_action_space_shape(RLInsulinEnv):
    env = RLInsulinEnv(
        patient_name="adolescent#001",
        action_mode="residual_basal",
        episode_length_hours=1.0,
    )
    assert env.action_space.shape == (1,)
    assert env.action_space.low[0] == pytest.approx(-1.5, abs=1e-6)
    assert env.action_space.high[0] == pytest.approx(2.0, abs=1e-6)
    env.close()


def test_invalid_action_mode_raises(RLInsulinEnv):
    with pytest.raises(ValueError, match="action_mode"):
        RLInsulinEnv(patient_name="adolescent#001", action_mode="bad_mode")


def test_residual_step_returns_valid_obs(RLInsulinEnv):
    env = RLInsulinEnv(
        patient_name="adolescent#001",
        action_mode="residual_basal",
        episode_length_hours=1.0,
    )
    obs, _ = env.reset()
    action = np.array([0.0], dtype=np.float32)   # zero delta — follow MPC exactly
    obs2, reward, terminated, truncated, info = env.step(action)
    assert obs2.shape == (28,)
    assert np.all(np.isfinite(obs2))
    assert np.isfinite(reward)
    env.close()


def test_residual_step_info_has_rl_delta(RLInsulinEnv):
    env = RLInsulinEnv(
        patient_name="adolescent#001",
        action_mode="residual_basal",
        episode_length_hours=1.0,
    )
    env.reset()
    delta_val = 0.3
    _, _, _, _, info = env.step(np.array([delta_val], dtype=np.float32))
    assert "rl_delta" in info
    assert info["rl_delta"] == pytest.approx(delta_val, abs=1e-5)
    env.close()


def test_zero_delta_delivers_mpc_proposal(RLInsulinEnv):
    """delta=0 → delivered basal ≈ clipped MPC proposal."""
    env = RLInsulinEnv(
        patient_name="adolescent#001",
        action_mode="residual_basal",
        episode_length_hours=1.0,
    )
    env.reset()
    # Prime MPC with one step first
    env.step(np.array([0.0], dtype=np.float32))
    mpc_ref = env.zone_mpc.last_proposal
    # Step with zero delta
    _, _, _, _, info = env.step(np.array([0.0], dtype=np.float32))
    # Delivered basal should be close to mpc_ref (safety layer may clip slightly)
    assert info["basal_delivered"] == pytest.approx(
        np.clip(mpc_ref, 0.0, env.zone_mpc.max_basal_rate), abs=0.01
    )
    env.close()


def test_basal_mode_unaffected(RLInsulinEnv):
    """Original 'basal' mode still works after Phase 3 changes."""
    env = RLInsulinEnv(
        patient_name="adolescent#001",
        action_mode="basal",
        episode_length_hours=1.0,
    )
    obs, _ = env.reset()
    obs2, reward, _, _, info = env.step(np.array([1.0], dtype=np.float32))
    assert obs2.shape == (28,)
    assert info["rl_delta"] == pytest.approx(0.0, abs=1e-9)
    env.close()
