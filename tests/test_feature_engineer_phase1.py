"""
Tests for the Phase 1 FeatureEngineer (EKF-based observation vector).

Verifies:
  - obs_dim is 22
  - Observation shape is correct and all values are finite
  - EKF output appears in the observation
  - Meal → COB → COB feature pipeline
  - IOB is reflected in the observation
  - MPC proposal placeholder is zero
  - reset() clears state and re-initialises the EKF
  - get_bg_trend() still works with the minimal CGM ring buffer
  - LongTermMemory and PatientProfile are still settable (diagnostic use)
"""

import numpy as np
import pytest
from src.agent.feature_engineer import FeatureEngineer, IOBTracker, LongTermMemory
from src.shared.types import MealContext, ExerciseContext, PatientProfile, BGTrend
from src.agent.glucose_model import GlucoseEKF


# ── Fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture
def fe():
    """Default FeatureEngineer with 5-min sample time."""
    return FeatureEngineer(sample_time_min=5)


def _seed(fe: FeatureEngineer, cgm: float = 120.0, n: int = 5) -> None:
    """Warm up the feature engineer with n identical CGM readings."""
    for _ in range(n):
        fe.update(cgm=cgm, insulin_dose=1.0, iob=0.5)


# ═══════════════════════════════════════════════════════════════════════════
# Observation dimension and shape
# ═══════════════════════════════════════════════════════════════════════════

def test_obs_dim_constant_is_22():
    assert FeatureEngineer.OBS_DIM == 22


def test_obs_dim_instance_is_22(fe):
    assert fe.obs_dim == 22


def test_build_observation_returns_correct_shape(fe):
    _seed(fe)
    obs = fe.build_observation(simulation_time_min=30.0)
    assert obs.shape == (22,)


def test_build_observation_dtype_float32(fe):
    _seed(fe)
    obs = fe.build_observation(simulation_time_min=0.0)
    assert obs.dtype == np.float32


def test_observation_all_finite(fe):
    """No NaN or Inf allowed in any feature."""
    _seed(fe, cgm=140.0, n=20)
    obs = fe.build_observation(simulation_time_min=100.0)
    assert np.all(np.isfinite(obs)), f"Non-finite values: {obs}"


# ═══════════════════════════════════════════════════════════════════════════
# EKF features in the observation
# ═══════════════════════════════════════════════════════════════════════════

def test_ekf_features_change_after_glucose_rise(fe):
    """
    After a sustained glucose rise, the EKF features (first 10 dims) should
    be different from the initial constant-glucose state.
    """
    _seed(fe, cgm=120.0, n=20)
    obs_flat = fe.build_observation(simulation_time_min=100.0)

    for _ in range(20):
        fe.update(cgm=220.0, insulin_dose=1.0, iob=0.5)
    obs_high = fe.build_observation(simulation_time_min=200.0)

    # G_est feature (index 0) should differ
    assert obs_high[0] != pytest.approx(obs_flat[0], abs=0.01)


def test_pred_error_is_in_observation(fe):
    """
    Prediction error (EKF feature index 6) should be nonzero after an
    unannounced sudden glucose rise.
    """
    _seed(fe, cgm=120.0, n=20)
    # Sudden unexplained rise — no cho_ingested_g passed
    for _ in range(5):
        fe.update(cgm=200.0, insulin_dose=0.5, iob=0.3)
    obs = fe.build_observation(simulation_time_min=100.0)
    pred_error_feature = obs[6]   # 7th EKF feature = pred_error / 30.0
    assert pred_error_feature != pytest.approx(0.0, abs=0.05)


# ═══════════════════════════════════════════════════════════════════════════
# COB feature
# ═══════════════════════════════════════════════════════════════════════════

def test_cob_feature_zero_without_meal(fe):
    """COB feature (index 10) should be near zero with no meal."""
    _seed(fe, cgm=120.0, n=10)
    obs = fe.build_observation(simulation_time_min=50.0)
    cob_feature = obs[10]
    assert cob_feature == pytest.approx(0.0, abs=0.01)


def test_cob_feature_nonzero_after_meal(fe):
    """After a meal announcement, COB feature should be > 0."""
    fe.update(cgm=120.0, insulin_dose=1.0, iob=0.5, cho_ingested_g=60.0)
    obs = fe.build_observation(simulation_time_min=5.0)
    cob_feature = obs[10]
    assert cob_feature > 0.0


def test_cob_feature_decays_over_time(fe):
    """COB feature should decrease step-by-step with no further meals."""
    fe.update(cgm=120.0, insulin_dose=1.0, iob=0.5, cho_ingested_g=60.0)
    obs_early = fe.build_observation(simulation_time_min=5.0)
    for _ in range(20):
        fe.update(cgm=130.0, insulin_dose=1.0, iob=0.5, cho_ingested_g=0.0)
    obs_late = fe.build_observation(simulation_time_min=105.0)
    assert obs_late[10] < obs_early[10]


# ═══════════════════════════════════════════════════════════════════════════
# IOB feature
# ═══════════════════════════════════════════════════════════════════════════

def test_iob_feature_reflects_current_iob(fe):
    """IOB feature (index 11) should scale with the passed iob value."""
    fe.update(cgm=120.0, insulin_dose=1.0, iob=5.0)
    obs_high = fe.build_observation(simulation_time_min=5.0)

    fe2 = FeatureEngineer(sample_time_min=5)
    fe2.update(cgm=120.0, insulin_dose=1.0, iob=0.0)
    obs_zero = fe2.build_observation(simulation_time_min=5.0)

    assert obs_high[11] > obs_zero[11]


def test_iob_feature_zero_when_iob_zero(fe):
    fe.update(cgm=120.0, insulin_dose=1.0, iob=0.0)
    obs = fe.build_observation(simulation_time_min=5.0)
    assert obs[11] == pytest.approx(0.0, abs=1e-5)


# ═══════════════════════════════════════════════════════════════════════════
# MPC proposal placeholder
# ═══════════════════════════════════════════════════════════════════════════

def test_mpc_proposal_placeholder_is_zero(fe):
    """Phase 1: MPC proposal (index 12) must always be 0.0."""
    _seed(fe)
    obs = fe.build_observation(simulation_time_min=0.0)
    assert obs[12] == pytest.approx(0.0, abs=1e-6)


def test_mpc_proposal_updates_via_setter(fe):
    fe.set_mpc_proposal(2.5)
    _seed(fe)
    obs = fe.build_observation(simulation_time_min=0.0)
    # 2.5 / 5.0 = 0.5 after normalisation
    assert obs[12] == pytest.approx(0.5, abs=1e-5)


# ═══════════════════════════════════════════════════════════════════════════
# Time-of-day encoding
# ═══════════════════════════════════════════════════════════════════════════

def test_time_features_are_cyclical(fe):
    """sin/cos of time-of-day should be in [-1, 1]."""
    _seed(fe)
    for t_min in [0.0, 60.0, 720.0, 1439.0]:
        obs = fe.build_observation(simulation_time_min=t_min)
        sin_feat, cos_feat = obs[13], obs[14]
        assert -1.0 <= sin_feat <= 1.0
        assert -1.0 <= cos_feat <= 1.0


def test_time_features_differ_morning_vs_evening(fe):
    _seed(fe)
    obs_morning = fe.build_observation(simulation_time_min=8 * 60)   # 8am
    obs_evening = fe.build_observation(simulation_time_min=20 * 60)  # 8pm
    assert obs_morning[13] != pytest.approx(obs_evening[13], abs=0.01)


# ═══════════════════════════════════════════════════════════════════════════
# Meal and exercise context features
# ═══════════════════════════════════════════════════════════════════════════

def test_meal_context_appears_in_observation(fe):
    _seed(fe)
    obs_no_meal = fe.build_observation(simulation_time_min=0.0).copy()

    fe.set_meal_context(MealContext(cho_grams=80.0, gi_score=0.7,
                                   time_since_meal_min=0.0, is_announced=True))
    obs_meal = fe.build_observation(simulation_time_min=0.0)

    # Meal features occupy indices 15-18; should differ from no-meal state
    assert not np.allclose(obs_no_meal[15:19], obs_meal[15:19])


def test_exercise_context_appears_in_observation(fe):
    _seed(fe)
    obs_no_ex = fe.build_observation(simulation_time_min=0.0).copy()

    fe.set_exercise_context(ExerciseContext(is_exercising=True,
                                            intensity=0.8, minutes_remaining=30.0))
    obs_ex = fe.build_observation(simulation_time_min=0.0)

    # Exercise features occupy indices 19-21
    assert not np.allclose(obs_no_ex[19:22], obs_ex[19:22])


# ═══════════════════════════════════════════════════════════════════════════
# reset()
# ═══════════════════════════════════════════════════════════════════════════

def test_reset_clears_cgm_buffer(fe):
    _seed(fe, cgm=180.0, n=10)
    fe.reset()
    # After reset, trend should default to STABLE (buffer empty)
    assert fe.get_bg_trend() == BGTrend.STABLE


def test_reset_clears_cob(fe):
    fe.update(cgm=120.0, insulin_dose=1.0, iob=0.0, cho_ingested_g=80.0)
    fe.reset()
    obs = fe.build_observation(simulation_time_min=0.0)
    assert obs[10] == pytest.approx(0.0, abs=1e-5)


def test_reset_zeroes_iob_feature(fe):
    fe.update(cgm=120.0, insulin_dose=1.0, iob=8.0)
    fe.reset()
    obs = fe.build_observation(simulation_time_min=0.0)
    assert obs[11] == pytest.approx(0.0, abs=1e-5)


def test_reset_with_initial_glucose_seeds_ekf(fe):
    """reset(initial_glucose=X) should prime G_est near X."""
    fe.reset(initial_glucose=160.0)
    fe.update(cgm=160.0, insulin_dose=1.0, iob=0.0)
    obs = fe.build_observation(simulation_time_min=5.0)
    # G_est feature index 0 is (G_est - 140) / 60; for G_est≈160 → ~0.33
    g_est_feature = obs[0]
    assert g_est_feature == pytest.approx((160.0 - 140.0) / 60.0, abs=0.1)


# ═══════════════════════════════════════════════════════════════════════════
# get_bg_trend()
# ═══════════════════════════════════════════════════════════════════════════

def test_bg_trend_stable_with_constant_cgm(fe):
    for _ in range(5):
        fe.update(cgm=120.0, insulin_dose=1.0, iob=0.5)
    assert fe.get_bg_trend() == BGTrend.STABLE


def test_bg_trend_rising_with_increasing_cgm(fe):
    for v in [100.0, 110.0, 125.0]:
        fe.update(cgm=v, insulin_dose=1.0, iob=0.5)
    assert fe.get_bg_trend() == BGTrend.RISING


def test_bg_trend_falling_with_decreasing_cgm(fe):
    for v in [150.0, 135.0, 115.0]:
        fe.update(cgm=v, insulin_dose=1.0, iob=0.5)
    assert fe.get_bg_trend() == BGTrend.FALLING


def test_bg_trend_stable_before_enough_readings(fe):
    fe.update(cgm=120.0, insulin_dose=1.0, iob=0.5)
    assert fe.get_bg_trend() == BGTrend.STABLE


# ═══════════════════════════════════════════════════════════════════════════
# Diagnostic state (LongTermMemory / PatientProfile)
# ═══════════════════════════════════════════════════════════════════════════

def test_long_term_memory_settable(fe):
    """set_long_term_memory() should not raise and should store the value."""
    mem = LongTermMemory(tir_24h=0.75, tar_24h=0.10, cgm_variance_24h=0.3, tbi_24h=30.0)
    fe.set_long_term_memory(mem)
    assert fe._long_term_memory.tir_24h == pytest.approx(0.75)


def test_patient_profile_settable(fe):
    profile = PatientProfile(icr=10.0, isf=45.0, basal_rate_u_hr=1.2)
    fe.set_patient_profile(profile)
    assert fe._patient_profile.icr == pytest.approx(10.0)


def test_long_term_memory_not_in_obs(fe):
    """
    Changing LongTermMemory must NOT affect the observation vector.
    This confirms it is diagnostic state only.
    """
    _seed(fe)
    obs_before = fe.build_observation(simulation_time_min=50.0).copy()
    fe.set_long_term_memory(LongTermMemory(tir_24h=0.9, tar_24h=0.05,
                                           cgm_variance_24h=0.1, tbi_24h=10.0))
    obs_after = fe.build_observation(simulation_time_min=50.0)
    np.testing.assert_array_equal(obs_before, obs_after)


def test_patient_profile_not_in_obs(fe):
    """
    Changing PatientProfile must NOT affect the observation vector in Phase 1.
    """
    _seed(fe)
    obs_before = fe.build_observation(simulation_time_min=50.0).copy()
    fe.set_patient_profile(PatientProfile(icr=5.0, isf=20.0, basal_rate_u_hr=3.0))
    obs_after = fe.build_observation(simulation_time_min=50.0)
    np.testing.assert_array_equal(obs_before, obs_after)


# ═══════════════════════════════════════════════════════════════════════════
# Backward-compatibility: deprecated constructor params
# ═══════════════════════════════════════════════════════════════════════════

def test_deprecated_history_lens_accepted_without_error():
    """FeatureEngineer must accept the old cgm/insulin_history_len kwargs."""
    fe = FeatureEngineer(
        sample_time_min=5,
        cgm_history_len=48,
        insulin_history_len=48,
    )
    fe.update(cgm=120.0, insulin_dose=1.0, iob=0.5)
    obs = fe.build_observation(simulation_time_min=5.0)
    assert obs.shape == (22,)


# ═══════════════════════════════════════════════════════════════════════════
# IOBTracker (still exported from feature_engineer module)
# ═══════════════════════════════════════════════════════════════════════════

def test_iob_tracker_still_importable():
    """IOBTracker must remain importable from feature_engineer for compat."""
    from src.agent.feature_engineer import IOBTracker
    t = IOBTracker(dia_hours=4.0, sample_time_min=5)
    t.update(0.0, 2.0)
    assert t.get_iob(0.0) == pytest.approx(2.0)
