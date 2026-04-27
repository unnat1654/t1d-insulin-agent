"""
Tests for Phase 2: ZoneMPCController.

Verifies:
  - compute_action returns a valid basal in [0, max_basal]
  - last_proposal is set correctly
  - High / low glucose scenarios recommend high / low basal
  - High IOB reduces the recommended basal
  - reset() clears warm start and last_proposal
  - Warm-start is used on subsequent calls
  - MPC proposal appears in obs[12] via FeatureEngineer.set_mpc_proposal
  - basal_glucose property exists on GlucoseEKF
  - LegacyMPCBaselineController and MPCBaselineController backward-compat alias work
  - Env integration: zone_mpc attribute present, proposal finite after a step
"""

import numpy as np
import pytest

from src.agent.glucose_model import GlucoseEKF
from src.agent.mpc_baseline import (
    ZoneMPCController,
    LegacyMPCBaselineController,
    MPCBaselineController,
)
from src.agent.feature_engineer import FeatureEngineer


# ── Fixtures ───────────────────────────────────────────────────────────────

def _warmed_ekf(cgm: float = 120.0, n: int = 5, sample_time: int = 5) -> GlucoseEKF:
    """Return an EKF warmed up with n identical CGM readings."""
    ekf = GlucoseEKF(sample_time_min=sample_time)
    for _ in range(n):
        ekf.update(cgm=cgm, iob=0.5)
    return ekf


@pytest.fixture
def ekf():
    return _warmed_ekf(cgm=120.0, n=5)


@pytest.fixture
def mpc(ekf):
    """ZoneMPC with shorter horizon for test speed."""
    return ZoneMPCController(
        ekf=ekf,
        horizon_steps=12,
        max_basal_rate=5.0,
        sample_time_min=5,
    )


# ═══════════════════════════════════════════════════════════════════════════
# compute_action — return value
# ═══════════════════════════════════════════════════════════════════════════

def test_compute_action_returns_float(mpc):
    result = mpc.compute_action(current_iob=1.0)
    assert isinstance(result, float)


def test_compute_action_in_valid_range(mpc):
    result = mpc.compute_action(current_iob=1.0)
    assert 0.0 <= result <= 5.0


def test_compute_action_finite(mpc):
    result = mpc.compute_action(current_iob=0.0)
    assert np.isfinite(result)


def test_last_proposal_matches_return_value(mpc):
    action = mpc.compute_action(current_iob=1.0)
    assert mpc.last_proposal == pytest.approx(action, abs=1e-9)


# ═══════════════════════════════════════════════════════════════════════════
# Glucose-conditioned behaviour
# ═══════════════════════════════════════════════════════════════════════════

def test_high_glucose_recommends_more_insulin_than_low():
    """
    EKF seeded at 250 mg/dL should produce a higher MPC proposal than
    EKF seeded at 70 mg/dL.
    """
    ekf_high = _warmed_ekf(cgm=250.0, n=15)
    mpc_high = ZoneMPCController(ekf=ekf_high, horizon_steps=12, max_basal_rate=5.0,
                                  sample_time_min=5)
    action_high = mpc_high.compute_action(current_iob=0.0)

    ekf_low = _warmed_ekf(cgm=70.0, n=15)
    mpc_low = ZoneMPCController(ekf=ekf_low, horizon_steps=12, max_basal_rate=5.0,
                                 sample_time_min=5)
    action_low = mpc_low.compute_action(current_iob=0.0)

    assert action_high > action_low


def test_low_glucose_with_high_iob_recommends_near_zero():
    """Near-hypoglycemic glucose + high IOB should suggest near-zero basal."""
    ekf = _warmed_ekf(cgm=72.0, n=10)
    mpc = ZoneMPCController(ekf=ekf, horizon_steps=12, max_basal_rate=5.0,
                             sample_time_min=5)
    action = mpc.compute_action(current_iob=4.0)
    assert action < 1.5   # should be substantially reduced


def test_in_zone_glucose_returns_finite_action(ekf, mpc):
    """When glucose is in [80, 140], MPC should still return a valid action."""
    # ekf seeded at 120 — squarely in zone
    action = mpc.compute_action(current_iob=1.0)
    assert np.isfinite(action)
    assert 0.0 <= action <= 5.0


# ═══════════════════════════════════════════════════════════════════════════
# IOB effect
# ═══════════════════════════════════════════════════════════════════════════

def test_high_iob_does_not_increase_basal(mpc):
    """
    Higher current IOB should not increase the recommended basal
    (the MPC should account for insulin already on board).
    """
    mpc.reset()
    action_low_iob = mpc.compute_action(current_iob=0.5)
    mpc.reset()
    action_high_iob = mpc.compute_action(current_iob=8.0)
    # With much more IOB, suggested basal should be ≤ that with low IOB
    # Allow 0.3 U/hr tolerance for SLSQP inexactness
    assert action_high_iob <= action_low_iob + 0.3


# ═══════════════════════════════════════════════════════════════════════════
# reset()
# ═══════════════════════════════════════════════════════════════════════════

def test_reset_clears_warm_start(mpc):
    mpc.compute_action(current_iob=1.0)
    assert mpc._warm_start is not None
    mpc.reset()
    assert mpc._warm_start is None


def test_reset_zeroes_last_proposal(mpc):
    mpc.compute_action(current_iob=1.0)
    mpc.reset()
    assert mpc.last_proposal == pytest.approx(0.0, abs=1e-9)


def test_compute_after_reset_still_valid(mpc):
    mpc.compute_action(current_iob=1.0)
    mpc.reset()
    action = mpc.compute_action(current_iob=1.0)
    assert 0.0 <= action <= 5.0


# ═══════════════════════════════════════════════════════════════════════════
# Warm-start
# ═══════════════════════════════════════════════════════════════════════════

def test_warm_start_set_after_first_call(mpc):
    assert mpc._warm_start is None
    mpc.compute_action(current_iob=1.0)
    assert mpc._warm_start is not None
    assert mpc._warm_start.shape == (mpc.horizon_steps,)


def test_two_consecutive_calls_both_valid(mpc):
    a1 = mpc.compute_action(current_iob=1.0)
    a2 = mpc.compute_action(current_iob=1.0)
    assert 0.0 <= a1 <= 5.0
    assert 0.0 <= a2 <= 5.0


# ═══════════════════════════════════════════════════════════════════════════
# No COB scenario
# ═══════════════════════════════════════════════════════════════════════════

def test_no_carbs_does_not_crash(mpc):
    """MPC rollout should be stable when COB = 0."""
    # Fresh EKF has COB = 0
    action = mpc.compute_action(current_iob=0.0)
    assert np.isfinite(action)


# ═══════════════════════════════════════════════════════════════════════════
# GlucoseEKF.basal_glucose property
# ═══════════════════════════════════════════════════════════════════════════

def test_basal_glucose_property_exists(ekf):
    bg = ekf.basal_glucose
    assert isinstance(bg, float)


def test_basal_glucose_is_positive(ekf):
    assert ekf.basal_glucose > 0.0


def test_basal_glucose_seeded_from_first_cgm():
    """After reset + first update with cgm=160, basal_glucose should be 160."""
    ekf = GlucoseEKF(sample_time_min=5)
    ekf.update(cgm=160.0, iob=0.0)
    assert ekf.basal_glucose == pytest.approx(160.0, abs=1e-6)


# ═══════════════════════════════════════════════════════════════════════════
# MPC proposal in FeatureEngineer observation
# ═══════════════════════════════════════════════════════════════════════════

def test_mpc_proposal_zero_by_default():
    """Phase 1 baseline: obs[12] is 0.0 unless set_mpc_proposal is called."""
    fe = FeatureEngineer(sample_time_min=5)
    for _ in range(5):
        fe.update(cgm=120.0, insulin_dose=1.0, iob=0.5)
    obs = fe.build_observation(simulation_time_min=25.0)
    assert obs[12] == pytest.approx(0.0, abs=1e-6)


def test_mpc_proposal_nonzero_after_set():
    fe = FeatureEngineer(sample_time_min=5)
    for _ in range(5):
        fe.update(cgm=120.0, insulin_dose=1.0, iob=0.5)
    fe.set_mpc_proposal(2.5)
    obs = fe.build_observation(simulation_time_min=25.0)
    assert obs[12] > 0.0


def test_mpc_proposal_normalisation():
    """set_mpc_proposal(5.0) → obs[12] = 5.0/5.0 = 1.0 (clipped at 2.0)."""
    fe = FeatureEngineer(sample_time_min=5)
    for _ in range(5):
        fe.update(cgm=120.0, insulin_dose=1.0, iob=0.5)
    fe.set_mpc_proposal(5.0)
    obs = fe.build_observation(simulation_time_min=25.0)
    assert obs[12] == pytest.approx(1.0, abs=1e-5)


# ═══════════════════════════════════════════════════════════════════════════
# Backward-compatibility
# ═══════════════════════════════════════════════════════════════════════════

def test_legacy_mpc_importable():
    ctrl = LegacyMPCBaselineController(target_bg=120.0)
    basal, bolus = ctrl.policy(cgm=150.0, iob=1.0, max_basal=5.0)
    assert 0.0 <= basal <= 5.0
    assert bolus >= 0.0


def test_mpc_baseline_controller_alias_works():
    """MPCBaselineController must still be importable and functional."""
    ctrl = MPCBaselineController(target_bg=120.0, max_bolus=10.0)
    ctrl.reset()
    basal, bolus = ctrl.policy(cgm=200.0, iob=0.0, max_basal=5.0)
    assert 0.0 <= basal <= 5.0


def test_legacy_high_bg_gives_bolus():
    ctrl = LegacyMPCBaselineController(target_bg=120.0)
    _, bolus = ctrl.policy(cgm=250.0, iob=0.0, max_basal=5.0)
    assert bolus > 0.0


# ═══════════════════════════════════════════════════════════════════════════
# Env integration
# ═══════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def RLInsulinEnv():
    """Import RLInsulinEnv, skip if simglucose's gym dep is unavailable."""
    try:
        from simglucose.envs.rl_insulin_env import RLInsulinEnv as _Env
        return _Env
    except (ImportError, ModuleNotFoundError):
        pytest.skip("simglucose gym dependency not installed")


def test_env_has_zone_mpc_attribute(RLInsulinEnv):
    env = RLInsulinEnv(patient_name="adolescent#001")
    assert hasattr(env, "zone_mpc")
    assert isinstance(env.zone_mpc, ZoneMPCController)
    env.close()


def test_env_mpc_proposal_finite_after_step(RLInsulinEnv):
    env = RLInsulinEnv(patient_name="adolescent#001", episode_length_hours=1.0)
    env.reset()
    env.step(np.array([1.0], dtype=np.float32))
    proposal = env.zone_mpc.last_proposal
    assert np.isfinite(proposal)
    assert 0.0 <= proposal <= env.zone_mpc.max_basal_rate
    env.close()


def test_env_mpc_proposal_in_step_info(RLInsulinEnv):
    env = RLInsulinEnv(patient_name="adolescent#001", episode_length_hours=1.0)
    env.reset()
    _, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))
    assert "mpc_proposal" in info
    assert np.isfinite(info["mpc_proposal"])
    env.close()


def test_env_mpc_resets_between_episodes(RLInsulinEnv):
    env = RLInsulinEnv(patient_name="adolescent#001", episode_length_hours=1.0)
    env.reset()
    env.step(np.array([1.0], dtype=np.float32))
    env.reset()
    assert env.zone_mpc.last_proposal == pytest.approx(0.0, abs=1e-9)
    env.close()
